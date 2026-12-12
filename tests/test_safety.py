"""Unit tests for Layer-2 sqlglot AST validation, writable-CTE detection, and `$n` binding."""

from __future__ import annotations

import pytest

from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode
from pg_diag_mcp.safety import (
    StatementKind,
    analyze_sql,
    bind_positional_params,
    ensure_explainable,
    ensure_read_only_select,
    validate_index_ddl,
)


def test_select_with_cte_excludes_cte_alias_from_referenced_tables() -> None:
    sql = """
    WITH recent_orders AS (
        SELECT id, user_id FROM orders WHERE status = $1
    )
    SELECT r.id, u.email
    FROM recent_orders r
    JOIN public.users u ON u.id = r.user_id;
    """
    res = analyze_sql(sql)
    assert res.kind == StatementKind.READ
    assert {t.qualified_name for t in res.referenced_tables} == {"orders", "public.users"}
    assert res.placeholders == [1]
    assert not res.normalized_sql.endswith(";")


def test_writable_cte_inside_select_is_classified_as_write_dml() -> None:
    sql = """
    WITH purged AS (
        DELETE FROM orders WHERE status = 'cancelled' RETURNING id
    )
    SELECT count(*) FROM purged
    """
    res = analyze_sql(sql)
    assert res.kind == StatementKind.WRITE_DML
    with pytest.raises(DiagnosticToolError) as exc_info:
        ensure_read_only_select(res, "compare_queries")
    assert exc_info.value.error_code == ErrorCode.SQL_FORBIDDEN_STATEMENT_TYPE


def test_multi_statement_injection_blocked() -> None:
    with pytest.raises(DiagnosticToolError) as exc_info:
        analyze_sql("SELECT 1; DROP TABLE orders;")
    assert exc_info.value.error_code == ErrorCode.SQL_MULTI_STATEMENT_FORBIDDEN


@pytest.mark.parametrize(
    "bad_sql",
    [
        "CREATE INDEX idx_orders_user ON orders (user_id)",
        "DROP TABLE orders",
        "VACUUM ANALYZE orders",
        "ANALYZE orders",
        "SET work_mem = '256MB'",
    ],
)
def test_ddl_and_maintenance_classified_forbidden(bad_sql: str) -> None:
    res = analyze_sql(bad_sql)
    assert res.kind == StatementKind.FORBIDDEN
    with pytest.raises(DiagnosticToolError) as exc_info:
        ensure_explainable(res)
    assert exc_info.value.error_code == ErrorCode.SQL_FORBIDDEN_STATEMENT_TYPE


@pytest.mark.parametrize(
    "fn_sql",
    [
        "SELECT pg_sleep(10)",
        "SELECT nextval('orders_id_seq')",
        "SELECT pg_terminate_backend(1234)",
    ],
)
def test_side_effect_functions_blocked(fn_sql: str) -> None:
    with pytest.raises(DiagnosticToolError) as exc_info:
        analyze_sql(fn_sql)
    assert exc_info.value.error_code == ErrorCode.SQL_FORBIDDEN_FUNCTION


def test_placeholder_binding_ignores_literals_and_escapes_percent() -> None:
    sql = (
        "SELECT * FROM products -- 50% discount\n"
        "WHERE title LIKE '%Pro%' AND attributes->>'price' <> '$99' "
        "AND category_id = $1 AND (merchant_id = $2 OR id % $1 = 0)"
    )
    analyzed = analyze_sql(sql)
    assert analyzed.placeholders == [1, 2]

    bound_sql, param_dict = bind_positional_params(
        analyzed.normalized_sql, analyzed.placeholders, [7, 42]
    )
    assert param_dict == {"p1": 7, "p2": 42}
    assert "'$99'" in bound_sql
    assert "'%%Pro%%'" in bound_sql
    assert "-- 50%% discount" in bound_sql
    assert "id %% %(p1)s = 0" in bound_sql
    assert "category_id = %(p1)s" in bound_sql
    assert "merchant_id = %(p2)s" in bound_sql


def test_missing_query_params_raises_actionable_error() -> None:
    analyzed = analyze_sql("SELECT * FROM orders WHERE user_id = $1 AND status = $2")
    with pytest.raises(DiagnosticToolError) as exc_info:
        bind_positional_params(analyzed.normalized_sql, analyzed.placeholders, [123])
    assert exc_info.value.error_code == ErrorCode.MISSING_QUERY_PARAMS
    assert "$2" in exc_info.value.message
    assert "generic" in exc_info.value.next_action


def test_validate_index_ddl_normalizes_concurrently_and_rejects_non_index() -> None:
    clean = validate_index_ddl(
        "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS idx_u_email ON users (lower(email));"
    )
    assert "CONCURRENTLY" not in clean.upper()
    assert "IF NOT EXISTS" not in clean.upper()
    assert clean.startswith("CREATE UNIQUE INDEX idx_u_email")

    with pytest.raises(DiagnosticToolError) as exc_info:
        validate_index_ddl("CREATE TABLE evil (id int)")
    assert exc_info.value.error_code == ErrorCode.INVALID_INDEX_DDL



@pytest.mark.parametrize(
    "sql_text",
    [
        "SELECT set_config('statement_timeout', '0', false)",
        "SELECT pg_catalog.set_config('enable_nestloop', 'off', true)",
        "SELECT 1 FROM orders WHERE SET_CONFIG('enable_nestloop', 'off', true) IS NOT NULL",
        'SELECT "set_config"(\'work_mem\', \'1GB\', false)',
    ],
)
def test_set_config_is_forbidden_inside_select(sql_text: str) -> None:
    """set_config() would change GUCs for the tool's later statements in the same call
    (e.g. disable statement_timeout before compare_queries' EXPLAIN ANALYZE)."""
    with pytest.raises(DiagnosticToolError):
        analyze_sql(sql_text)
    # read-only inspection of settings stays allowed
    assert not analyze_sql("SELECT current_setting('work_mem')").has_side_effect_functions


@pytest.mark.parametrize(
    "sql_text",
    [
        # string-executing wrappers hide a blocked call from the parser
        "SELECT query_to_xml('SELECT set_' || 'config(''statement_timeout'', ''0'', false)', true, false, '') IS NOT NULL",
        "SELECT * FROM orders WHERE pg_catalog.query_to_xml('SELECT 1', true, false, '') IS NOT NULL",
        "SELECT query_to_xmlschema('SELECT 1', true, false, '')",
        "SELECT query_to_xml_and_xmlschema('SELECT 1', true, false, '')",
        "SELECT cursor_to_xml('c', 1, true, false, '')",
        "SELECT * FROM ts_stat('SELECT to_tsvector(set_' || 'config(''work_mem'', ''1GB'', false))')",
        "SELECT ts_rewrite(to_tsquery('a'), 'SELECT to_tsquery(''a''), to_tsquery(''b'')')",
        "SELECT SCHEMA_TO_XML('public', true, false, '')",
        "SELECT database_to_xmlschema(true, false, '')",
    ],
)
def test_sql_string_executing_functions_are_forbidden(sql_text: str) -> None:
    with pytest.raises(DiagnosticToolError) as exc_info:
        analyze_sql(sql_text)
    assert exc_info.value.error_code == ErrorCode.SQL_FORBIDDEN_FUNCTION
    # plain XML / full-text functions that do not execute SQL strings stay allowed
    assert analyze_sql("SELECT to_tsvector('a b'), xmlelement(name x, 1)") is not None


@pytest.mark.parametrize(
    "sql_text",
    [
        "SELECT pg_advisory_lock(1)",
        "SELECT pg_try_advisory_lock(424242)",
        "SELECT pg_advisory_lock_shared(1)",
        "SELECT pg_try_advisory_lock_shared(1, 2)",
        "SELECT pg_advisory_xact_lock(1)",
        "SELECT pg_try_advisory_xact_lock_shared(1)",
        "SELECT pg_catalog.PG_TRY_ADVISORY_LOCK(1)",
        "SELECT * FROM orders WHERE pg_try_advisory_lock(id)",
        "SELECT pg_advisory_unlock_all()",
    ],
)
def test_advisory_lock_family_is_forbidden(sql_text: str) -> None:
    """Session-level advisory locks survive the sandbox ROLLBACK, so the whole family is
    blocked by name prefix rather than one function at a time."""
    with pytest.raises(DiagnosticToolError) as exc_info:
        analyze_sql(sql_text)
    assert exc_info.value.error_code == ErrorCode.SQL_FORBIDDEN_FUNCTION


# ------------------------------------------------- post-benchmark hardening (after M3)

@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * INTO t_copy FROM orders",
        "SELECT id INTO TEMP t_copy FROM orders",
        "SELECT id INTO UNLOGGED TABLE t_copy FROM orders WHERE id < 10",
        "WITH c AS (SELECT 1 AS a) SELECT a INTO t2 FROM c",
        "SELECT 1 AS a UNION SELECT 2 INTO t3",
    ],
)
def test_select_into_creates_a_table_and_is_forbidden(sql: str) -> None:
    res = analyze_sql(sql)
    assert res.kind == StatementKind.FORBIDDEN
    with pytest.raises(DiagnosticToolError) as exc:
        ensure_explainable(res)
    assert exc.value.error_code == ErrorCode.SQL_FORBIDDEN_STATEMENT_TYPE
    with pytest.raises(DiagnosticToolError):
        ensure_read_only_select(res, tool_name="compare_queries")


@pytest.mark.parametrize(
    "call",
    [
        "pg_stat_file('postgresql.conf')",
        "pg_ls_logdir()",
        "pg_ls_waldir()",
        "pg_ls_tmpdir()",
        "pg_ls_archive_statusdir()",
        "pg_read_file('pg_hba.conf')",
        "pg_current_logfile()",
        "pg_export_snapshot()",
        "pg_notify('chan', 'x')",
        "pg_stat_reset_shared('io')",
        "pg_stat_reset_single_table_counters('orders'::regclass)",
        "pg_create_logical_replication_slot('s', 'pgoutput')",
        "pg_create_restore_point('x')",
        "pg_drop_replication_slot('s')",
        "pg_replication_slot_advance('s', '0/0'::pg_lsn)",
        "pg_logical_slot_get_changes('s', NULL, NULL)",
        "pg_logical_emit_message(false, 'p', 'x')",
        "pg_replication_origin_create('o')",
        "pg_switch_wal()",
        "pg_promote()",
        "pg_wal_replay_pause()",
        "pg_backup_start('x')",
        "pg_log_backend_memory_contexts(pg_backend_pid())",
        "pg_restore_relation_stats('schemaname', 'public', 'relname', 'orders', 'relpages', 1)",
        "pg_clear_attribute_stats('public', 'orders', 'id', false)",
        "lo_create(0)",
        "lo_from_bytea(0, 'x')",
        "lowrite(0, 'x')",
        "dblink_connect('host=x')",
        "pg_catalog.pg_ls_logdir()",
        "PG_STAT_FILE('x')",
    ],
)
def test_side_effect_and_host_functions_are_blocked(call: str) -> None:
    for sql in (f"SELECT {call}", f"SELECT * FROM orders WHERE EXISTS (SELECT {call})"):
        with pytest.raises(DiagnosticToolError) as exc:
            analyze_sql(sql)
        assert exc.value.error_code == ErrorCode.SQL_FORBIDDEN_FUNCTION, sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT pg_size_pretty(pg_relation_size('orders'))",
        "SELECT pg_get_indexdef(indexrelid) FROM pg_index",
        "SELECT pg_stat_get_live_tuples('orders'::regclass)",
        "SELECT * FROM pgstattuple_approx('orders'::regclass)",
        "SELECT lower(email), log(10, 100), length(email) FROM users",
        "SELECT date_trunc('day', created_at), count(*) FROM orders GROUP BY 1",
        "SELECT * FROM pg_stat_statements ORDER BY total_exec_time DESC LIMIT 5",
        "SELECT * FROM hypopg_list_indexes",
        # Profile E simulates indexes with HypoPG directly; it must keep working.
        "SELECT * FROM hypopg_create_index('CREATE INDEX ON orders (user_id)')",
        "SELECT hypopg_reset()",
    ],
)
def test_ordinary_diagnostic_queries_stay_allowed(sql: str) -> None:
    assert analyze_sql(sql).kind == StatementKind.READ


@pytest.mark.parametrize(
    "ddl",
    [
        "CREATE INDEX ON orders ((pg_sleep(10)))",
        "CREATE INDEX idx_x ON orders ((pg_sleep(1) IS NOT NULL))",
        "CREATE INDEX idx_p ON orders (customer_id) WHERE pg_sleep(1) IS NOT NULL",
        "CREATE INDEX idx_d ON orders ((dblink_exec('x', 'DROP TABLE t')))",
        "CREATE INDEX idx_s ON orders (id) WHERE set_config('statement_timeout', '0', false) = ''",
    ],
)
def test_index_ddl_rejects_side_effect_functions_in_expressions_and_predicates(ddl: str) -> None:
    with pytest.raises(DiagnosticToolError) as exc_info:
        validate_index_ddl(ddl)
    assert exc_info.value.error_code == ErrorCode.SQL_FORBIDDEN_FUNCTION


@pytest.mark.parametrize(
    "ddl",
    [
        "CREATE INDEX idx_l ON users (lower(email))",
        "CREATE INDEX idx_p ON orders (customer_id) WHERE status = 'pending'",
        "CREATE INDEX idx_c ON orders (coalesce(region, 'none'), created_at DESC)",
    ],
)
def test_index_ddl_keeps_ordinary_expressions_and_predicates(ddl: str) -> None:
    assert validate_index_ddl(ddl).startswith("CREATE INDEX")
