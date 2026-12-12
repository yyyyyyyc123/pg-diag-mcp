# pg-diag-mcp

English | [简体中文](README.zh-CN.md)

**Agent-ergonomic PostgreSQL slow-query diagnostic MCP Server + Multi-Model Tool-Design Ablation Benchmark.**

**[▶ Try the online demo](https://yyyyyyyc123.github.io/pg-diag-mcp/)**: watch an AI diagnose a slow query step by step through the real tools, in your browser, no install.

[![Slow-SQL web console: the AI's tool-call trace, metrics labelled by their source, and the submitted rewrite](docs/images/web-console-main.png)](https://yyyyyyyc123.github.io/pg-diag-mcp/)

> Can a fast, inexpensive model armed with well-designed coarse-grained diagnostic tools outperform a frontier model given only raw `execute_sql`?

**Status: a research prototype and a pre-registered benchmark, not a production DBA tool.** The
answer on this benchmark was *no*: the tools did not significantly raise pass@1 over raw SQL for any model (for
the two cheaper configurations raw SQL scored higher); they
cut steps and cost ([findings](#benchmark-findings-m3-pre-registered)). The server is usable on a
development database, and the benchmark, its audit trail and the negative result are the main
contribution.

Full architecture, M0–M3 experimental design, safety invariants, and statistical methodology are documented in [`docs/DESIGN.md`](docs/DESIGN.md).

## Highlights

- **7 Coarse-Grained, Context-Budgeted Tools** (`db_overview`, `find_slow_queries`, `get_query_context`, `explain_query`, `inspect_table`, `simulate_indexes`, `compare_queries`) — tools eliminate mechanical catalog stitching and plan noise while leaving root-cause reasoning to the model.
- **Deterministic Skew-Aware `auto_sample`**: `explain_query(..., auto_sample=True)` deterministically samples high-frequency (`most_common_vals`) and low-frequency (`histogram_bounds` non-MCV) parameter bindings from `pg_stats` without randomness, annotates plan divergence, and falls back to `EXPLAIN (GENERIC_PLAN)` (`sampling: "fallback_generic"`) when `sqlglot` cannot unambiguously map a parameter to a column (`LIMIT $1`, `func($1)`, `IN (...)`). **Limit:** its bindings come from the same statistics it is meant to check, so it cannot surface a value the statistics have never seen — the mechanism behind blind_005 below.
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

Point the server at **your own database**, with a read-only role (the database needs
`pg_stat_statements`, and `hypopg` for `simulate_indexes`):

```bash
uvx --from . pg-diag-mcp --dsn "postgresql://READONLY_USER:PASSWORD@HOST:5432/DBNAME"
```

No database at hand? Use the bundled PostgreSQL 18 (read-only role `mcp_readonly`, `hypopg`,
`pg_stat_statements`, `pgstattuple`):

```bash
docker compose up -d
# An empty database with the extensions installed: checks the connection and the tools
uvx --from . pg-diag-mcp --dsn "postgresql://mcp_readonly:mcp_readonly_pass@127.0.0.1:54329/postgres"

# Something to diagnose: seed once (a few minutes), then build a trial database with a real slow
# query and keep it open. It prints `readonly_dsn`: pass that as --dsn until you press Enter.
uv sync
.venv/bin/python scripts/seed_ecommerce.py
.venv/bin/python scripts/scenario_ctl.py trial dev_001_orders_by_user_missing_index --hold
```

`bench_template` is the benchmark's **template database**: it is only ever cloned, and does not
accept connections (it does not exist before seeding, and seeding locks it with
`ALLOW_CONNECTIONS = false`). Do not use it as `--dsn`.

The benchmark database is published on `127.0.0.1` only, and its default passwords are public
(they are in this repository): keep it that way, or set `PG_BIND` and new passwords in `.env`
before exposing it (see [`.env.example`](.env.example)). It is a local test database, not a
template for production.

Client configuration for **Claude Desktop, Claude Code and Cursor**: [`examples/mcp/`](examples/mcp/).
Environment variables: [`.env.example`](.env.example). Options: `--profile A..E`,
`--statement-timeout-ms`, `--transport stdio|sse|streamable-http`. The `sse` and
`streamable-http` transports listen on `127.0.0.1:8000` **without authentication**: any process
or user on the machine can call the tools with the server's database role. Use them locally only,
and never forward or proxy the port without authentication in front. Security model:
[`SECURITY.md`](SECURITY.md).

## Web Console (local)

**[▶ Try the online demo](https://yyyyyyyc123.github.io/pg-diag-mcp/)**: four recorded diagnoses replayed in your browser, no install.

A local page that shows a diagnosis step by step: one evidence card per real tool call (plan
hot spots, parameter-skew sampling, HypoPG cost comparison, rewrite equivalence check, the
submitted fix), with every number labelled by where it comes from: *measured in a read-only
transaction*, *HypoPG planner estimate*, *measured by the grader on an isolated clone*, or
*single run, indicative only*.

![Dark theme: hot nodes of an EXPLAIN ANALYZE plan, with row-estimate errors flagged](docs/images/web-console-dark.png)

*Dark theme: the hot nodes of an `EXPLAIN ANALYZE` plan from the same diagnosis, with row-estimate errors flagged.*

### 1. Try it with nothing configured

No database, no API key: replay recorded diagnoses and paste your own `EXPLAIN` output.

```bash
git clone https://github.com/yyyyyyyc123/pg-diag-mcp.git && cd pg-diag-mcp
uv sync
uv run pg-diag-ui            # then open http://127.0.0.1:8765
```

- **Replay** shows four real benchmark runs bundled with the package (DeepSeek, full tool set
  `A`, four different root causes), each with the grader's verdict. To browse all 809 recorded
  runs instead: `(cd results/m3-blind && tar -xJf trials-and-runlog.tar.xz)`.
- **Paste execution plan** turns `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` output into a hot-node
  view. It is parsed in the browser; nothing is sent anywhere.

### 2. Live diagnosis on your own database

The model calls the same seven MCP tools, through a real `pg-diag-mcp` server process, under
the same system prompt as the benchmark. Use a read-only role, as for the MCP server above.

```bash
uv sync --extra web                     # adds LiteLLM, which talks to the model
cp .env.example .env                    # set DEEPSEEK_API_KEY (or ANTHROPIC_API_KEY, see below)
uv run pg-diag-ui --dsn "postgresql://mcp_readonly:…@host:5432/yourdb"
```

Pick a query from `pg_stat_statements`, paste one, or leave both empty to let the model find the
costliest query itself. Each run is saved under `runs/web/` and shows up in replay. A run with
`deepseek-flash-think` costs about $0.02. The database needs `pg_stat_statements` and `hypopg`
(see the Docker setup above).

**Changing the model.** `--model` takes a name from
[`model_registry.toml`](src/pg_diag_mcp/bench/model_registry.toml): `deepseek-flash-think`
(default), `deepseek-v4-pro-think`, `claude-sonnet-5-5`, `claude-opus-5-5`, `claude-haiku-5-5`, …
The key comes from the matching variable (`DEEPSEEK_API_KEY`, `ANTHROPIC_API_KEY`). For another
provider, copy the registry, add an entry with any [LiteLLM model id](https://docs.litellm.ai/docs/providers),
and pass `--registry my_models.toml --model my-model`.

Each live diagnosis stops once its model cost reaches `--max-cost-usd` (default 0.50 USD at the
registry's standard price; `0` disables the limit). A run that fails or is cancelled midway is
still saved for replay. Other options: `--port`, `--max-steps`, `--runs-dir`, `--results-dir`,
`--env-file` (`uv run pg-diag-ui --help`). The console is a local tool with no user accounts: it binds to
`127.0.0.1`, answers only requests addressed to a loopback name (against DNS rebinding), and
refuses cross-site API requests — any method — and non-JSON run requests (against CSRF from
other web pages). Binding any other address needs `--insecure-network`, which then requires a
random access token printed in the start-up URL (exchanged for a cookie and removed from the URL
on first use); anyone holding that URL can spend your API key, and the console speaks plain HTTP,
so use a TLS proxy on a network you do not trust. Other processes of your own user on this machine
are not kept out. Like any LLM agent over a database, live diagnosis sends query text, plans,
statistics and (profile E) result rows to the model provider, and text stored in the database
reaches the model as tool output: use it on databases whose contents you may share with the
provider. `python -m pg_diag_mcp.web.export_demo -o demo.html`
writes a self-contained page with recorded runs embedded, for hosting a static demo.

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

## Benchmark Findings (M3, pre-registered)

> **Short answer to the headline question: not on this benchmark.** Giving DeepSeek models the
> 7-tool profile A instead of a single `execute_sql` tool (profile E) did **not** significantly raise pass@1 for
> any model, and for both `deepseek-flash` configurations the raw-SQL baseline scored higher
> (not significant). What the tools did buy is **efficiency**: the same pass rate in far fewer steps
> and tokens. Design, hypotheses and analysis were locked before the run
> ([`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md), tag `prereg-v1`); all 360 trials,
> trajectories and deviations are in [`results/m3-blind/`](results/m3-blind/).

**Setup.** 10 blind scenarios written after the tool freeze × K = 3 runs. `deepseek-flash`
without and with thinking on all five profiles, `deepseek-v4-pro` with thinking on A and E: 360
trials, 25 steps max, DeepSeek first-party API, **$9.40** at standard price ($4.70 billed off-peak).
A trial passes when the submitted fix, executed on a fresh clone, reaches the scenario's
reduction threshold (shared + temp buffers, or rows) with an allowed fix type. The submitted
`root_cause` is recorded but does not decide pass/fail (20 passes named a wrong one). The allowed
fix types are **not** shown to the model: 6 of the 10 scenarios accept any fix type, 4 restrict it
(blind_005, blind_010: no rewrite; blind_007: rewrite only; blind_009: config only), and 46
submissions were failed on fix type without being executed — see the exploratory re-grade under
blind_009.

![pass@1 with 95% CI per model and profile](docs/assets/m3-pass-at-1.svg)

| Configuration | A full | B −hints | C −budget | D −coarse | E raw SQL |
|---|---|---|---|---|---|
| flash, no thinking | 53.3% | 50.0% | 73.3% | 56.7% | 76.7% |
| flash, thinking | 76.7% | 80.0% | 80.0% | 80.0% | 90.0% |
| v4-pro, thinking | 80.0% | — | — | — | 76.7% |

**Pre-registered tests** (paired over the 10 scenarios; two-stage cluster bootstrap CI, exact
sign-flip p):

| Hypothesis | a − b pass@1 [95% CI] | p (Holm) | Result |
|---|---|---|---|
| H1 A > E, flash no-think | −23.3 [−56.7, +10.0] | 0.75 | not supported |
| H1 A > E, flash think | −13.3 [−36.7, 0.0] | 1.00 | not supported |
| H1 A > E, v4-pro think | +3.3 [−10.0, +20.0] | 1.00 | not supported |
| H2a flash no-think A ≥ flash think E − 25 | −36.7 [−66.7, −10.0] | — | fails, ends the fixed sequence |
| H2b flash think A ≥ v4-pro think E − 25 | 0.0 [−13.3, +13.3] | — | non-inferior, **exploratory only** (H2a failed first) |
| H2b flash no-think A ≥ v4-pro think E − 25 | −23.3 [−53.3, +6.7] | — | fails |
| H3–H5 ablations (6 tests) | largest: no-think A − C −20.0 [−43.3, −3.3] | ≥ 0.75 | none significant |

With 10 scenarios the design detects only differences of roughly 30 points or more (simulated
before the run), so "not significant" is not "no difference" — but the direction for the flash
models is the opposite of H1.

Counting only passes whose `root_cause` is also right (exploratory) gives the same picture:
A vs E is 14 vs 22 of 30 for flash without thinking, 21 vs 27 with thinking, 24 vs 23 for v4-pro.
The largest ablation effect is the output budget for the non-thinking model: removing it (C) gave
73.3% against A's 53.3% (CI −43.3 to −3.3; Holm-adjusted p ≥ 0.75, so not significant), a hint
that truncation can cost a weaker model accuracy.

![Cost and effort against pass@1](docs/assets/m3-cost-efficiency.svg)

**Where the tools pay off: cost and effort.**

- `flash` with thinking on profile A ties `v4-pro` with thinking on raw SQL (76.7% each, the
  H2b-think comparison) for **1/7.7 of the cost per pass** ($0.020 vs $0.154) and **8 vs 25
  median steps** — v4-pro on E used all 25 steps in 17 of its 30 trials.
- For `v4-pro` itself, A vs E: 0% vs 10% unsubmitted trials, **33% lower total cost**
  ($2.38 vs $3.53), similar pass@1 (80.0% vs 76.7%).
- Profile E is the most token-hungry profile for every model (flash think E: 7.4M input tokens vs
  2.9M on A), but its pass rate kept the cost per pass low for the cheap model.
- Thinking helps `flash` on every profile (+6.7 to +30 points); the thinking model solves
  blind_007, blind_008 and blind_010 3/3 on every profile, the non-thinking one 0–3/3 depending
  on the profile.

![Passes per scenario](docs/assets/m3-scenarios.svg)

**What the tools can and cannot see.** The A–D tools never return result rows. They observe the
data through three channels besides the planner's own statistics: `EXPLAIN ANALYZE` actual row
counts (with estimate-vs-actual mismatch flags), `pgstattuple` measurements (live/dead tuples,
bloat), and activity counters (`n_mod_since_analyze`, `pg_stat_statements`). Where those channels
reach the fault, the tools work; where the evidence lives only in the data values, they do not:

| Scenario type (blind) | A–D (tools) | E (raw SQL) |
|---|---|---|
| index / non-sargable predicate (001–004) | 107/108 | 34/36 |
| bloat (006) — measured by `pgstattuple` | 26/27 | 9/9 |
| join / subquery (007, 008) | 39/54 | 15/18 |
| statistics: dropped column statistics (010) — `EXPLAIN ANALYZE` flagged the misestimate in every A–D run that used it | 17/27 | 9/9 |
| statistics: a value missing from the MCV list (005) — normalized away by `pg_stat_statements`, sampled around by `auto_sample` | 0/27 | 6/9 |
| configuration (009) | 0/27 | 0/9 |

So the tools are not blind to every fault in which the planner's model is wrong (006, 010), but
statistics faults are where they lose to raw SQL, and a value that only a `GROUP BY` over the data
reveals is invisible to them (005). The stale-statistics warning that should trigger such a probe
does not come from the planner: it is computed from the modification counters and the measured
live-tuple count, and it fired in 19 of the 27 A–D runs of blind_005 — the tools raised the flag
but offered no way to look at the values.

Two scenarios decide most of the picture.

### blind_005 — a new payment provider the statistics have never seen

`payments` gained 200k rows for a new provider, `'klarna'`, after the last `ANALYZE`; the
provider MCV list still holds only the four old providers, so `provider = 'klarna'` is estimated
at ~1 row and the report query probes `orders` 200k times in a nested loop. The fix is
`ANALYZE payments`; an index does not change the estimate (and is a pre-registered negative fix).

- **No A–D run passed (0/27); E passed 6/9.** Every E run found the new value with one query,
  `SELECT provider, count(*) FROM payments GROUP BY 1` (9/9 runs saw `'klarna'`); no A–D tool
  output ever contained `'klarna'` (0/27), and 26 of the 27 A–D runs submitted an index (24 of them covering, with `INCLUDE`).
- The A–D tools return plans, statistics and metadata, never result rows: even the one A–D run
  that asked for `GROUP BY provider` got a plan back through `explain_query`. `pg_stat_statements`
  normalizes the literal away, and `explain_query(auto_sample=True)` (18 of 27 runs) draws its
  bindings from the same stale `pg_stats` — it bound `'paypal'` (MCV) and `'stripe'` (histogram)
  and reported `plans_differ: false`, which made the stale estimate look confirmed.
- The tools did warn: in 19 of 27 runs `inspect_table(payments)` returned
  `stats_potentially_stale: true` (200k rows modified since analyze, 40% of the table). The
  models weighed that below the plan evidence and the `simulate_indexes` cost drop, which rests on
  the same misestimate.

**Design lesson.** A sampling helper must not draw only from the statistics it is supposed to
check. When a table's statistics are flagged stale, `auto_sample` should say that its bindings
come from those statistics and offer a bounded *distribution probe* — the actual top-N values of
the filtered column with counts (`TABLESAMPLE` or a `LIMIT`-ed `GROUP BY` under the statement
timeout) — so that a value missing from `most_common_vals` becomes visible; `simulate_indexes`
should carry the same warning, since its cost comparison inherits the estimate.

### blind_009 — `work_mem = 64kB` set at database level

Someone capped memory with `ALTER DATABASE … SET work_mem = '64kB'`; the risk-review query's
`IN (subquery)` inside an `OR` can no longer be hashed and is rescanned for every order of the
merchant. The pre-registered fix type is `config` (`SET work_mem = '16MB'`, `RESET work_mem`):
an index or a rewrite only routes around a database-wide starvation of every hash and sort.

- **0 of 36 trials passed — every configuration and profile.** 28 submitted an index, 8 a rewrite
  (5 `EXISTS`, 2 `UNION`, 1 other); the grader rejected all 36 by fix type before executing them.
  More telling: **no trial named
  `configuration_bottleneck` as the root cause** (28 index, 7 join/subquery, 1 non-sargable).
- The signal was on screen: all 27 A–D runs saw `"work_mem": "64kB"` in tool output (`db_overview`,
  `explain_query`, `simulate_indexes`, `get_query_context`), E runs only 2 of 9. But `db_overview` lists it as
  a bare value among the key settings; its `non_default_planner_settings` section — the one that
  says what differs from the defaults and where it was set — scans only the `Query Tuning`
  category and therefore omits `work_mem` (category *Resource Usage / Memory*) with its
  `source = database`.

**Design lesson.** Report non-default settings from every planner-relevant category (memory
included) with their `source`, and let `explain_query` connect a non-hashed `SubPlan` /
`Materialize` rescan to the `work_mem` it needed. The scenario is a fair test of diagnosis — the
root-cause answers were wrong regardless of the fix-type rule — but it is one scenario.

**Exploratory re-grade without the fix-type rule (not pre-registered).** The 46 submissions failed
on fix type in M3 were executed and measured on fresh clones with every fix type allowed
([`scripts/regrade_any_fix_type.py`](scripts/regrade_any_fix_type.py),
[`sensitivity-any-fix-type.json`](results/m3-blind/sensitivity-any-fix-type.json)). blind_009: the 28 indexes reduce the work by
7% (still fail), but **the 8 rewrites reduce it by 90–95% and would pass** — 7 of them from
profile E (flash no-think 2, flash think 3, v4-pro 2), 1 from flash think C. blind_007: the 9
indexes make the query 147% worse; blind_005: the one rewrite changes nothing. Under this rule,
pass@1 would be flash no-think E 83.3%, flash think C 83.3% and E 100%, v4-pro E 83.3%; every
other cell is unchanged. The fix-type rule therefore decided 8 trials, all in blind_009, and 7
of them were E trials: it made raw SQL look worse, not better, so it does not explain the
headline result (dropping it widens the gap against H1).

**Limitations.** One provider family, 10 scenarios, K = 3; the blind scenarios were written by
the tools' author (after the freeze) and there is no independent replication yet; each scenario
is one injected fault on a synthetic 2.26M-row database with the slow query at the top of
`pg_stat_statements`, without concurrent load, locks, replication or connection pooling; the tools were tuned on dev-set
dry runs of `deepseek-chat` (now served as `deepseek-flash` without thinking), which should have
favoured profile A, not E. A provider outage during the run exhausted the re-runs of 149 trials;
they were re-run with `--max-retries 4`, a disclosed deviation
([`results/m3-blind/DEVIATIONS.md`](results/m3-blind/DEVIATIONS.md)). The tool code is frozen at
`m1-freeze`; the lessons above are for a future tool version and are not applied to these results.
After the run, the SQL guard received security fixes on `main` (stricter function denylist,
`SELECT ... INTO` refused); the published results used the `m1-freeze` code, and replaying the
agents' SQL through the new guard changes no graded call
([`DEVIATIONS.md`](results/m3-blind/DEVIATIONS.md#after-the-run-security-fixes-to-the-tool-code-2026-12-09)).

**Reproduce.** The blind matrix runs only from a clean checkout of the `prereg-v1` tag (the
runner refuses anything else; `main` has newer tool code). Start the database from `main` first:
the compose file at the tag still publishes it on all interfaces.

```bash
uv sync --extra bench --extra dev
docker compose up -d && .venv/bin/python scripts/seed_ecommerce.py
cp .env.example .env   # add your provider key
git checkout prereg-v1 && uv sync --extra bench --extra dev
.venv/bin/python scripts/run_matrix.py --models deepseek-flash-nothink deepseek-flash-think \
    deepseek-v4-pro-think --model-profiles deepseek-v4-pro-think=A,E --split blind --k 3 \
    --max-cost-usd 25 --prereg-tag prereg-v1 --env-file .env --out results/m3-blind-rerun
git checkout main
# Regenerate the committed report and charts (extract the trajectories first: the
# error-recovery column reads them)
(cd results/m3-blind && tar -xJf trials-and-runlog.tar.xz)
.venv/bin/python scripts/bench_report.py results/m3-blind --hypotheses docs/prereg_hypotheses.toml
.venv/bin/python scripts/make_charts.py results/m3-blind --out docs/assets
```

Other models: add an entry to `src/pg_diag_mcp/bench/model_registry.toml` (LiteLLM model string,
request parameters, prices). A blind run must start from a clean checkout of the pre-registration
tag; `run_matrix.py --max-consecutive-errors` (default 3) pauses the run during a provider outage.

## Milestone Status

- [x] **M0**: `docs/DESIGN.md`, repository skeleton, pinned PG 18.7 + source-built `hypopg` + `pg_stat_statements` + `pgstattuple` Docker setup, deterministic e-commerce generator (`tiny` … `10m`, default `medium`), PG18 statistics export/import, `TEMPLATE` clone manager.
- [x] **M1**: 7 diagnostic MCP tools (`auto_sample`, same-connection `hypopg`, float-tolerant `compare_queries`, 3-tier degradation), 2-layer safety sandbox, ablation profiles `A`–`E`, unit tests.
- [x] **M2**: Scenario runner (clone → setup → `bench_app` replay → validity gate), deterministic grader, agent harness and dry-run script (`scripts/dry_run.py`); **22 self-validating scenarios**: 12 dev scenarios (six target classes × 2; used for the DeepSeek dry runs of Profiles A, D and E, fixes listed in DESIGN 5.4) and **10 blind scenarios** (`scenarios/blind/blind_001`–`blind_010`: index ×2, non-sargable ×2, statistics ×2, join/subquery ×2, bloat ×1, configuration ×1), authored independently after the final `m1-freeze` (tool code, descriptions, error texts, `submit_diagnosis` schema and system prompt locked). The blind set was first run by the pre-registered M3 matrix.
- [x] **M3**: Pre-registration locked at tag `prereg-v1` ([`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md)), multi-model LiteLLM matrix runner (resumable, budget-capped, DeepSeek cache-hit/miss and off-peak cost accounting), two-stage cluster bootstrap CIs, exact sign-flip tests with Holm / fixed-sequence correction. Blind run: 3 DeepSeek configurations (`deepseek-flash` without / with thinking, `deepseek-v4-pro` with thinking) × profiles × 10 blind scenarios × K = 3 = **360 trials**, $9.40 at standard price; results, audit archive and the disclosed deviations in [`results/m3-blind/`](results/m3-blind/).
- [x] **M4**: Deterministic SVG charts (`scripts/make_charts.py`, standard library only, light and dark mode), benchmark findings with the blind_005 / blind_009 mechanism analyses, harness hardening after the M3 outage (unwrapped provider errors with HTTP status, consecutive-error stop, retries after fresh trials), open-source packaging (MIT license, `.env.example`, MCP client examples for Claude Desktop, Claude Code and Cursor). Left for the maintainer: a demo recording and listing in MCP directories once the repository is public.
