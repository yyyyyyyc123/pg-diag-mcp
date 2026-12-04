-- ---------------------------------------------------------------------------
-- 01_roles_and_extensions.sql (PostgreSQL 18)
-- Sets up extensions in template1/postgres and creates the strict read-only
-- role `mcp_readonly` as the primary database-level safety boundary.
-- ---------------------------------------------------------------------------

-- 1. Create the read-only MCP diagnostic role (First Line of Defense)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mcp_readonly') THEN
        CREATE ROLE mcp_readonly WITH
            LOGIN
            PASSWORD 'mcp_readonly_pass'
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOREPLICATION
            NOBYPASSRLS;
    END IF;
END
$$;

-- Grant read-only access across all user tables & statistics
GRANT pg_read_all_data TO mcp_readonly;
GRANT pg_read_all_stats TO mcp_readonly;

-- Enforce conservative server-side timeouts on the diagnostic role
ALTER ROLE mcp_readonly SET statement_timeout = '10s';
ALTER ROLE mcp_readonly SET lock_timeout = '2s';
ALTER ROLE mcp_readonly SET idle_in_transaction_session_timeout = '30s';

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
GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO mcp_readonly;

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
GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO mcp_readonly;
