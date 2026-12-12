# Security

pg-diag-mcp is a research prototype that connects an LLM agent to a PostgreSQL database. This
page says what it defends against, what it does not, and how to report a problem.

## Supported versions

Fixes go into the latest `0.1.x` release only. The `m1-freeze` and `prereg-v1` tags preserve
the code the published benchmark ran and are never patched.

## Reporting a vulnerability

Please report privately through GitHub: **Security → Report a vulnerability** on this
repository. Do not open a public issue with exploit details. Fixes are released as a new patch
version with a note in the release.

## Threat model

### MCP server (`pg-diag-mcp`)

The server runs SQL that a model chose. It is designed so that this SQL cannot change data or
the server's own sandbox:

- **The database role is the boundary.** Connect with a read-only role (the bundled
  `mcp_readonly` has `pg_read_all_data`, `pg_read_all_stats` and nothing else). Everything below
  is defence in depth, not a substitute for it.
- Every statement is parsed (`sqlglot`) and must be a single read: DDL, DML (including
  writable CTEs and `SELECT … FOR UPDATE` / `FOR SHARE`), `SELECT … INTO`, `SET` and a denylist
  of side-effect functions (sleep, file and large-object access, advisory locks, dblink,
  replication, statistics reset and import, `set_config`, `query_to_xml` / `table_to_xml`, …)
  are refused.
- Statements run in a `READ ONLY` transaction that is always rolled back, with
  `statement_timeout` and `lock_timeout` re-applied before each statement (both at least
  100 ms; `0` is rejected).
- `EXPLAIN ANALYZE` of DML runs only with `--allow-write-analyze`, inside a rolled-back
  transaction.
- Database errors are returned with connection passwords removed.

Not covered:

- A role with write privileges. The parser guard is not a complete SQL sandbox; with such a
  role, a statement it fails to classify could write.
- `hypopg` hypothetical indexes created by a tool call live on until the pooled connection
  closes. They change plans but no data.
- `pg_stat_statements` shows the text of every user's queries to a role that may read it.
- The `sse` and `streamable-http` transports have **no authentication**. They listen on
  `127.0.0.1:8000` with Host / Origin checks against DNS rebinding, but any local process or
  user can call the tools. Use `stdio` unless you put authentication in front.

### Web console (`pg-diag-ui`)

The console has no user accounts and acts with your model API key and database role.

- It binds to `127.0.0.1` and accepts only requests addressed to a loopback name (DNS
  rebinding) and coming from its own origin (CSRF). Every `/api/*` request and every request
  other than GET / HEAD / OPTIONS is checked.
- Responses forbid framing (`X-Frame-Options: DENY`, `frame-ancestors 'none'`) and carry a
  Content Security Policy that lets the page load only itself and its fonts and connect only to
  the console.
- Binding another address needs `--insecure-network` and then a random access token. The
  console speaks plain HTTP: on an untrusted network, put it behind a TLS proxy.
- Each live run is capped by `--max-steps` and `--max-cost-usd` (default 0.50 USD), and the
  request body by 64 KiB. The MCP server subprocess gets a minimal environment, without model
  API keys, `PGPASSWORD` or the benchmark's `PG_BENCH_*` connection strings.

Not covered: other processes running as your own OS user. They can read your `.env`, your API
keys and the console's saved runs, and they can call the console like you can.

### Data sent to the model provider

Like any LLM agent with database access, live diagnosis sends the query text, execution plans,
table definitions and planner statistics to the model provider. Profile `E` (`execute_sql`)
also sends result rows. Text stored in the database can reach the model as tool output and may
try to steer it (prompt injection); the read-only boundary above is what limits the damage.
Use live diagnosis only on databases whose contents you may share with the provider.

### Benchmark setup

The Docker database uses public default passwords and is published on `127.0.0.1` only. It is a
local test database: change the passwords (`.env`) before exposing it. The grader applies
submitted fixes as a superuser on throwaway clones. Submitted queries are measured as the
read-only role, fix statements run under a 300 s `statement_timeout`, and maintenance commands
are limited to user tables.
