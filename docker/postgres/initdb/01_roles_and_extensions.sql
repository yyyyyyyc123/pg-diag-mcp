-- ---------------------------------------------------------------------------
-- 01_roles_and_extensions.sql (PostgreSQL 18)
-- Sets up extensions in template1/postgres and creates the strict read-only
-- role `mcp_readonly` as the primary database-level safety boundary.
-- ---------------------------------------------------------------------------

-- Passwords come from the container environment (docker-compose.yml: MCP_READONLY_PASSWORD,
-- BENCH_APP_PASSWORD), with the public defaults of this repository when unset. They are applied
-- when the data volume is first initialized; to change them later use ALTER ROLE ... PASSWORD.
\getenv ro_password MCP_READONLY_PASSWORD
\if :{?ro_password}
\else
\set ro_password 'mcp_readonly_pass'
\endif
\getenv app_password BENCH_APP_PASSWORD
\if :{?app_password}
\else
\set app_password 'bench_app_pass'
\endif

-- 1. Create the read-only MCP diagnostic role (First Line of Defense)
SELECT format(
    'CREATE ROLE mcp_readonly WITH LOGIN PASSWORD %L NOSUPERUSER NOCREATEDB NOCREATEROLE '
    'NOREPLICATION NOBYPASSRLS', :'ro_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mcp_readonly')
\gexec

-- Grant read-only access across all user tables & statistics
GRANT pg_read_all_data TO mcp_readonly;
GRANT pg_read_all_stats TO mcp_readonly;
-- pg_stat_scan_tables: required for pgstattuple_approx() (counter-independent bloat metric)
GRANT pg_stat_scan_tables TO mcp_readonly;

-- Enforce conservative server-side timeouts on the diagnostic role
ALTER ROLE mcp_readonly SET statement_timeout = '10s';
ALTER ROLE mcp_readonly SET lock_timeout = '2s';
ALTER ROLE mcp_readonly SET idle_in_transaction_session_timeout = '30s';

-- NOTE: Never use `GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO mcp_readonly`.
-- That blanket grant re-enables functions that extensions deliberately REVOKE from
-- PUBLIC -- most importantly pg_stat_statements_reset(), which clears shared memory
-- and is NOT blocked by READ ONLY transactions. hypopg / pg_trgm / btree_* functions
-- are already executable by PUBLIC; pgstattuple functions are covered by the
-- pg_stat_scan_tables role granted above.

-- 1b. Workload-replay role `bench_app`. The benchmark harness replays each scenario's
--     workload as this role so pg_stat_statements attributes the "application" queries to a
--     user distinct from mcp_readonly (find_slow_queries hides the caller's own statements).
--     The runner also re-applies this idempotently (TemplateCloneManager.ensure_bench_roles),
--     so existing data volumes do not need to be re-initialized.
SELECT format(
    'CREATE ROLE bench_app WITH LOGIN PASSWORD %L NOSUPERUSER NOCREATEDB NOCREATEROLE '
    'NOREPLICATION NOBYPASSRLS', :'app_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'bench_app')
\gexec
GRANT pg_read_all_data TO bench_app;
ALTER ROLE bench_app SET statement_timeout = '60s';

-- 2. Install required & diagnostic extensions into template1 so every created
--    or cloned database inherits them automatically (including pgstattuple).
\connect template1

CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
CREATE EXTENSION IF NOT EXISTS hypopg;
CREATE EXTENSION IF NOT EXISTS pgstattuple;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS btree_gin;
CREATE EXTENSION IF NOT EXISTS btree_gist;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO mcp_readonly;
REVOKE EXECUTE ON FUNCTION pg_stat_statements_reset(oid, oid, bigint, boolean) FROM mcp_readonly;

-- 3. Also enable extensions in the default `postgres` maintenance database
\connect postgres

CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
CREATE EXTENSION IF NOT EXISTS hypopg;
CREATE EXTENSION IF NOT EXISTS pgstattuple;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS btree_gin;
CREATE EXTENSION IF NOT EXISTS btree_gist;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO mcp_readonly;
REVOKE EXECUTE ON FUNCTION pg_stat_statements_reset(oid, oid, bigint, boolean) FROM mcp_readonly;
