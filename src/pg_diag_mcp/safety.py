"""Layer-2 SQL safety validation, AST inspection, and `$n` parameter binding via sqlglot."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from pg_diag_mcp.errors import DiagnosticToolError, ErrorCode


class StatementKind(StrEnum):
    READ = "READ"
    WRITE_DML = "WRITE_DML"
    FORBIDDEN = "FORBIDDEN"


@dataclass(frozen=True)
class TableRef:
    schema_name: str | None
    table_name: str

    @property
    def qualified_name(self) -> str:
        return f"{self.schema_name}.{self.table_name}" if self.schema_name else self.table_name


@dataclass(frozen=True)
class AnalyzedSQL:
    normalized_sql: str
    kind: StatementKind
    referenced_tables: list[TableRef]
    placeholders: list[int]
    has_side_effect_functions: bool


# Functions disallowed even inside SELECT because they mutate state, sleep, or touch host resources
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "nextval",
        "setval",
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "lo_import",
        "lo_export",
        "lo_unlink",
        "dblink",
        "dblink_exec",
        "pg_stat_reset",
        "pg_stat_statements_reset",
        # set_config() changes GUCs from inside a SELECT. Changes are rolled back with each
        # sandbox, but within one tool call they apply to the tool's later statements, e.g.
        # set_config('statement_timeout', '0', false) in compare_queries' original query
        # disables the timeout for its subsequent EXPLAIN ANALYZE.
        "set_config",
        # Functions that execute a SQL string passed as an argument. The string is opaque to
        # the parser, so they could smuggle any blocked call past this check, e.g.
        # query_to_xml('SELECT set_' || 'config(''statement_timeout'', ''0'', false)', ...).
        # The per-statement timeout guard in db.py is the second line of defence.
        "query_to_xml",
        "query_to_xmlschema",
        "query_to_xml_and_xmlschema",
        "cursor_to_xml",
        "cursor_to_xmlschema",
        "database_to_xml",
        "database_to_xmlschema",
        "database_to_xml_and_xmlschema",
        "schema_to_xml",
        "schema_to_xmlschema",
        "schema_to_xml_and_xmlschema",
        "ts_stat",
        "ts_rewrite",
        # Post-benchmark hardening (after M3; see results/m3-blind/DEVIATIONS.md). Each of these
        # is also refused by PostgreSQL for the default mcp_readonly role or undone by the
        # sandbox ROLLBACK, except where noted; the guard must hold on its own as well.
        "pg_stat_file",
        "pg_current_logfile",
        "pg_export_snapshot",
        "pg_notify",
        "pg_promote",
        "pg_switch_wal",
        "pg_backup_start",
        "pg_backup_stop",
        "pg_stat_force_next_flush",
        "pg_import_system_collations",
        "pg_prewarm",
        "loread",
        "lowrite",
        # Second hardening pass (v0.1.2). table_to_xml* run a full scan of any table named in a
        # string, which the table extraction above cannot see. The BRIN / GIN maintenance
        # functions write to an index outside the query, and hypopg_hide_index hides a *real*
        # index from the planner for the rest of the pooled connection's life (it is not undone
        # by the sandbox ROLLBACK), silently changing every later plan.
        "table_to_xml",
        "table_to_xmlschema",
        "table_to_xml_and_xmlschema",
        "brin_summarize_new_values",
        "brin_summarize_range",
        "brin_desummarize_range",
        "gin_clean_pending_list",
        "hypopg_hide_index",
    }
)

# Whole families blocked by name prefix, so no variant slips through. Session-level advisory
# locks (pg_advisory_lock, pg_try_advisory_lock, ..._shared) survive the sandbox ROLLBACK and
# would stay held on the pooled connection until the MCP process exits, blocking any
# application that uses the same lock key. The pool also releases them on check-in (db.py).
_FORBIDDEN_FUNCTION_PREFIXES = (
    "pg_advisory",
    "pg_try_advisory",
    # Server files and directories: pg_ls_dir, pg_ls_logdir, pg_ls_waldir, pg_ls_tmpdir, ...;
    # pg_read_file / pg_read_binary_file; adminpack's pg_file_write / _rename / _unlink / _sync.
    "pg_ls_",
    "pg_read_",
    "pg_file_",
    # Large objects: lo_import, lo_export, lo_create, lo_put, lo_unlink, lo_from_bytea, ...
    "lo_",
    # Every statistics reset: pg_stat_reset, _shared, _single_table_counters, _slru, ...
    "pg_stat_reset",
    # Replication slots, origins and logical decoding. pg_logical_emit_message(false, ...)
    # writes WAL that ROLLBACK does not undo, and PUBLIC may execute it.
    "pg_create_",
    "pg_drop_replication",
    "pg_copy_",
    "pg_replication_slot",
    "pg_replication_origin",
    "pg_sync_replication",
    "pg_logical_",
    # WAL replay control, and server-log writers (pg_log_backend_memory_contexts, ...).
    "pg_wal_replay_",
    "pg_log_",
    # PG18 statistics import: pg_restore_relation_stats, pg_clear_attribute_stats, ...
    "pg_restore_",
    "pg_clear_",
    # Every dblink entry point (dblink_connect, dblink_send_query, ...).
    "dblink",
)
# Deliberately NOT blocked: the other hypopg_* functions. A hypothetical index lives in the
# backend's memory and survives the sandbox ROLLBACK on that pooled connection, but it changes no
# data and is how Profile E (execute_sql only) simulates indexes: 40 of its M3 trials did so.
# hypopg_hide_index (above) is the exception: it hides an index that exists.


def is_forbidden_function(name: str) -> bool:
    lowered = name.lower()
    return lowered in _FORBIDDEN_FUNCTIONS or lowered.startswith(_FORBIDDEN_FUNCTION_PREFIXES)


_WRITE_DML_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Merge)
_READ_ROOT_NODES = (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)

_DOLLAR_TAG_RE = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*\$|\$\$")
_IDENT_CHAR_RE = re.compile(r"[A-Za-z0-9_$]")


def _scan_sql_outside_literals(
    sql_text: str,
) -> tuple[list[int], list[tuple[int, int, int]], list[int]]:
    """Lexically scan PostgreSQL text to locate `$n` placeholders and `%` characters.

    Ignores single-quoted strings (`'...'`), double-quoted identifiers (`"..."`),
    dollar-quoted strings (`$$...$$` / `$tag$...$tag$`), `--` line comments, and
    nested `/* ... */` block comments.

    Returns:
        - sorted unique placeholder numbers `[1, 2, ...]`
        - list of `(start_idx, end_idx, param_num)` spans for `$n` occurrences
        - list of character offsets of literal `%` outside quotes/comments AND inside
          single-quoted literals (since psycopg3 scans the whole query string for `%`
          whenever a parameter dict is passed!).
    """
    n = len(sql_text)
    i = 0
    param_spans: list[tuple[int, int, int]] = []
    param_nums: set[int] = set()
    percent_positions: list[int] = []

    while i < n:
        ch = sql_text[i]

        # Track ALL `%` characters in the raw SQL so psycopg3 parameter formatting never trips
        if ch == "%":
            percent_positions.append(i)
            i += 1
            continue

        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql_text[i + 1] == "-":
            newline = sql_text.find("\n", i + 2)
            end_comment = n if newline == -1 else newline
            for k in range(i + 2, end_comment):
                if sql_text[k] == "%":
                    percent_positions.append(k)
            if newline == -1:
                break
            i = newline + 1
            continue

        # Nested block comment: /* ... */
        if ch == "/" and i + 1 < n and sql_text[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if sql_text[i] == "/" and i + 1 < n and sql_text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif sql_text[i] == "*" and i + 1 < n and sql_text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if sql_text[i] == "%":
                        percent_positions.append(i)
                    i += 1
            continue

        # Single-quoted string literal (handles '' and E'...')
        if ch == "'":
            is_escape_str = i > 0 and sql_text[i - 1] in {"e", "E"}
            i += 1
            while i < n:
                if sql_text[i] == "%":
                    percent_positions.append(i)
                if is_escape_str and sql_text[i] == "\\" and i + 1 < n:
                    if sql_text[i + 1] == "%":
                        percent_positions.append(i + 1)
                    i += 2
                    continue
                if sql_text[i] == "'":
                    if i + 1 < n and sql_text[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue

        # Double-quoted identifier
        if ch == '"':
            i += 1
            while i < n:
                if sql_text[i] == "%":
                    percent_positions.append(i)
                if sql_text[i] == '"':
                    if i + 1 < n and sql_text[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue

        # Dollar-quoted string (`$$...$$` or `$tag$...$tag$`) vs positional `$1`
        if ch == "$":
            prev_is_ident = i > 0 and bool(_IDENT_CHAR_RE.match(sql_text[i - 1]))
            if not prev_is_ident:
                # Check positional parameter `$1`, `$2`, ...
                j = i + 1
                while j < n and sql_text[j].isdigit():
                    j += 1
                if j > i + 1 and (j == n or not _IDENT_CHAR_RE.match(sql_text[j])):
                    num = int(sql_text[i + 1 : j])
                    if num >= 1:
                        param_nums.add(num)
                        param_spans.append((i, j, num))
                    i = j
                    continue

                # Check dollar-quoted string tag
                m = _DOLLAR_TAG_RE.match(sql_text, i)
                if m:
                    tag = m.group(0)
                    end_pos = sql_text.find(tag, m.end())
                    if end_pos != -1:
                        for k in range(m.end(), end_pos):
                            if sql_text[k] == "%":
                                percent_positions.append(k)
                        i = end_pos + len(tag)
                        continue

        i += 1

    return sorted(param_nums), param_spans, percent_positions


def _extract_function_names(tree: exp.Expression) -> set[str]:
    names: set[str] = set()
    for fn in tree.find_all(exp.Func):
        if isinstance(fn, exp.Anonymous):
            names.add(fn.name.lower())
        else:
            sql_name = fn.sql_name().lower()
            names.add(sql_name)
            if hasattr(fn, "name") and fn.name:
                names.add(fn.name.lower())
    return names


def _extract_tables(tree: exp.Expression) -> list[TableRef]:
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE) if cte.alias_or_name}
    seen: set[tuple[str | None, str]] = set()
    refs: list[TableRef] = []
    for tbl in tree.find_all(exp.Table):
        name = tbl.name
        if not name:
            continue
        schema = tbl.db or None
        if schema is None and name.lower() in cte_names:
            continue
        key = (schema.lower() if schema else None, name.lower())
        if key not in seen:
            seen.add(key)
            refs.append(TableRef(schema_name=schema, table_name=name))
    return refs


def analyze_sql(sql_text: str) -> AnalyzedSQL:
    """Parse and validate a single PostgreSQL statement via sqlglot."""
    cleaned = sql_text.strip()
    if not cleaned:
        raise DiagnosticToolError(
            error_code=ErrorCode.SQL_EMPTY,
            message="SQL string cannot be empty.",
            hint="Provide a non-empty single SQL query.",
            next_action="Pass a valid SQL query or query_id from find_slow_queries.",
        )

    try:
        statements = [s for s in sqlglot.parse(cleaned, read="postgres") if s is not None]
    except ParseError as exc:
        raise DiagnosticToolError(
            error_code=ErrorCode.SQL_SYNTAX_ERROR,
            message=f"SQL parse error: {exc}",
            hint="Verify valid PostgreSQL syntax (unclosed quotes, trailing tokens, or invalid clauses).",
            next_action="Fix the SQL syntax before calling explain_query or compare_queries.",
        ) from exc

    if not statements:
        raise DiagnosticToolError(
            error_code=ErrorCode.SQL_EMPTY,
            message="SQL contains only comments or whitespace.",
            hint="Provide a concrete SQL statement.",
            next_action="Pass a SELECT/DML statement to analyze.",
        )

    if len(statements) > 1:
        raise DiagnosticToolError(
            error_code=ErrorCode.SQL_MULTI_STATEMENT_FORBIDDEN,
            message=f"Multiple SQL statements ({len(statements)}) are forbidden; pass exactly 1 statement.",
            hint="Multi-statement batches are blocked by the AST safety layer.",
            next_action="Submit one SQL query at a time.",
        )

    root = statements[0]

    # Strip trailing semicolon(s) from original SQL while preserving exact dialect expressions
    normalized = cleaned.rstrip()
    while normalized.endswith(";"):
        normalized = normalized[:-1].rstrip()

    # Check forbidden side-effect / admin functions anywhere in AST
    fn_names = _extract_function_names(root)
    bad_fns = sorted(fn for fn in fn_names if is_forbidden_function(fn))
    if bad_fns:
        raise DiagnosticToolError(
            error_code=ErrorCode.SQL_FORBIDDEN_FUNCTION,
            message=f"Query invokes disallowed side-effect/admin function(s): {', '.join(bad_fns)}.",
            hint="Functions that mutate sequences, sleep, manage sessions, or read files are blocked.",
            next_action="Remove side-effect function calls or inspect plan with mode='estimate'.",
        )

    # Classify statement kind (including detecting writable CTEs inside SELECT!)
    has_nested_dml = any(isinstance(node, _WRITE_DML_NODES) for node in root.walk())
    has_ddl_or_cmd = any(
        isinstance(
            node,
            (
                exp.Create,
                exp.Drop,
                exp.Alter,
                exp.TruncateTable,
                exp.Command,
                exp.Transaction,
                exp.Commit,
                exp.Rollback,
                exp.Set,
                exp.Grant,
                exp.Copy,
                # SELECT ... INTO creates a table: DDL, whatever the root node looks like.
                exp.Into,
            ),
        )
        for node in root.walk()
    )

    # SELECT ... FOR UPDATE / NO KEY UPDATE / SHARE / KEY SHARE (anywhere, CTEs and subqueries
    # included) takes row locks and needs UPDATE privilege: it is not a read. Classified like DML,
    # it can still be planned (EXPLAIN without ANALYZE takes no row lock) but is never executed
    # by the read-only paths (compare_queries, execute_sql, the grader).
    has_row_lock = any(isinstance(node, exp.Lock) for node in root.walk())

    if has_ddl_or_cmd:
        kind = StatementKind.FORBIDDEN
    elif isinstance(root, _WRITE_DML_NODES) or (
        isinstance(root, _READ_ROOT_NODES) and (has_nested_dml or has_row_lock)
    ):
        kind = StatementKind.WRITE_DML
    elif isinstance(root, _READ_ROOT_NODES):
        kind = StatementKind.READ
    else:
        kind = StatementKind.FORBIDDEN

    placeholders, _, _ = _scan_sql_outside_literals(normalized)

    return AnalyzedSQL(
        normalized_sql=normalized,
        kind=kind,
        referenced_tables=_extract_tables(root),
        placeholders=placeholders,
        has_side_effect_functions=bool(bad_fns),
    )


def ensure_read_only_select(analyzed: AnalyzedSQL, tool_name: str) -> None:
    """Ensure the analyzed SQL is a pure read-only SELECT/set query (no DML/DDL)."""
    if analyzed.kind != StatementKind.READ:
        raise DiagnosticToolError(
            error_code=ErrorCode.SQL_FORBIDDEN_STATEMENT_TYPE,
            message=f"{tool_name} only accepts read-only SELECT queries (got {analyzed.kind}).",
            hint=(
                "DDL, maintenance commands (VACUUM/ANALYZE), and write DML are never executed "
                f"by {tool_name}."
            ),
            next_action=(
                "Use simulate_indexes to test CREATE INDEX virtually, or pass a pure SELECT "
                "query to compare_queries."
            ),
        )


def ensure_explainable(analyzed: AnalyzedSQL) -> None:
    """Ensure the statement is either READ or WRITE_DML (never DDL/VACUUM/SET/EXPLAIN)."""
    if analyzed.kind == StatementKind.FORBIDDEN:
        raise DiagnosticToolError(
            error_code=ErrorCode.SQL_FORBIDDEN_STATEMENT_TYPE,
            message="Only SELECT or DML (INSERT/UPDATE/DELETE) queries can be explained.",
            hint=(
                "Do not wrap the query in EXPLAIN yourself, and never pass DDL (CREATE/ALTER/DROP) "
                "or maintenance statements (VACUUM/ANALYZE) to explain_query."
            ),
            next_action=(
                "Pass the bare SQL query without 'EXPLAIN', or use simulate_indexes to evaluate "
                "candidate CREATE INDEX statements."
            ),
        )


def validate_index_ddl(ddl: str) -> str:
    """Validate that `ddl` is a single `CREATE [UNIQUE] INDEX` statement for hypopg.

    Strips `CONCURRENTLY` and `IF NOT EXISTS` if present so `hypopg_create_index()`
    accepts the definition cleanly across all hypopg versions, while never executing
    the DDL directly.
    """
    cleaned = ddl.strip().rstrip(";").strip()
    if not cleaned:
        raise DiagnosticToolError(
            error_code=ErrorCode.INVALID_INDEX_DDL,
            message="Candidate index DDL cannot be empty.",
            hint="Provide a valid 'CREATE INDEX ... ON table (...)' statement.",
            next_action="Pass 1 to 3 valid CREATE INDEX statements in index_ddls.",
        )

    try:
        parsed = [s for s in sqlglot.parse(cleaned, read="postgres") if s is not None]
    except ParseError as exc:
        raise DiagnosticToolError(
            error_code=ErrorCode.INVALID_INDEX_DDL,
            message=f"Invalid CREATE INDEX syntax: {exc}",
            hint="Check index column expressions, operator classes, and parentheses.",
            next_action="Fix the CREATE INDEX syntax and retry simulate_indexes.",
        ) from exc

    if len(parsed) != 1 or not isinstance(parsed[0], exp.Create):
        raise DiagnosticToolError(
            error_code=ErrorCode.INVALID_INDEX_DDL,
            message=f"Expected a single CREATE INDEX statement, got: {cleaned[:120]!r}",
            hint="simulate_indexes only accepts CREATE [UNIQUE] INDEX statements.",
            next_action="Remove non-index statements and pass only CREATE INDEX DDLs.",
        )

    create_node: exp.Create = parsed[0]
    kind = (create_node.args.get("kind") or "").upper()
    if kind != "INDEX":
        raise DiagnosticToolError(
            error_code=ErrorCode.INVALID_INDEX_DDL,
            message=f"Expected CREATE INDEX, got CREATE {kind or 'OBJECT'}.",
            hint="Only virtual index creation is supported by hypopg.",
            next_action="Pass only CREATE [UNIQUE] INDEX ... ON ... statements.",
        )

    # Index expressions and partial-index WHERE predicates are evaluated by the planner
    # (hypopg estimates them), so they get the same side-effect function check as queries.
    bad_fns = sorted(fn for fn in _extract_function_names(create_node) if is_forbidden_function(fn))
    if bad_fns:
        raise DiagnosticToolError(
            error_code=ErrorCode.SQL_FORBIDDEN_FUNCTION,
            message=f"Index DDL invokes disallowed side-effect/admin function(s): {', '.join(bad_fns)}.",
            hint="Index expressions and partial-index predicates may not call side-effect functions.",
            next_action="Use plain columns or immutable expressions in the candidate index.",
        )

    # Normalize away CONCURRENTLY / IF NOT EXISTS for hypopg_create_index compatibility
    normalized_ddl = re.sub(
        r"\bCREATE\s+(UNIQUE\s+)?INDEX\s+CONCURRENTLY\b",
        lambda m: f"CREATE {m.group(1) or ''}INDEX",
        cleaned,
        count=1,
        flags=re.IGNORECASE,
    )
    normalized_ddl = re.sub(
        r"\bINDEX\s+IF\s+NOT\s+EXISTS\b",
        "INDEX",
        normalized_ddl,
        count=1,
        flags=re.IGNORECASE,
    )
    return normalized_ddl


def _pg_ident(node: Any) -> str | None:
    """PostgreSQL's spelling of an identifier: unquoted names fold to lower case."""
    if node is None:
        return None
    if isinstance(node, exp.Identifier):
        return node.this if node.quoted else node.this.lower()
    name = getattr(node, "name", None) or str(node)
    return name.lower() if name else None


def index_ddl_names(ddl: str) -> tuple[str | None, str | None, str | None, bool]:
    """(index name or None, table schema or None, table name, IF NOT EXISTS) of a CREATE INDEX
    that `validate_index_ddl` accepted, as PostgreSQL would resolve the identifiers."""
    create = sqlglot.parse_one(ddl.strip().rstrip(";"), read="postgres")
    index = create.this
    name_node = index.args.get("this") if isinstance(index, exp.Index) else None
    table = index.args.get("table") if isinstance(index, exp.Index) else None
    index_name = _pg_ident(name_node) if name_node is not None and getattr(name_node, "this", None) else None
    schema = _pg_ident(table.args.get("db")) if table is not None and table.args.get("db") else None
    table_name = _pg_ident(table.this) if table is not None else None
    return index_name, schema, table_name, bool(create.args.get("exists"))


def bind_positional_params(
    sql_text: str,
    placeholders: Sequence[int],
    params: Sequence[Any] | None,
) -> tuple[str, dict[str, Any] | None]:
    """Rewrite PostgreSQL `$1..$n` placeholders into safe psycopg3 `%(p1)s` bindings.

    Escapes pre-existing `%` characters (such as `LIKE '%foo'` or `id % 10`) to `%%`
    so psycopg3 never misinterprets SQL operators/wildcards as Python format specifiers.
    """
    if not placeholders:
        return sql_text, None

    max_idx = max(placeholders)
    if params is None or len(params) < max_idx:
        provided = 0 if params is None else len(params)
        missing = [f"${k}" for k in placeholders if k > provided]
        raise DiagnosticToolError(
            error_code=ErrorCode.MISSING_QUERY_PARAMS,
            message=(
                f"Query contains positional placeholders ({', '.join(f'${k}' for k in placeholders)}), "
                f"but {provided} parameter value(s) were supplied (missing {', '.join(missing)})."
            ),
            hint=(
                "Queries normalized by pg_stat_statements use '$1, $2, ...' placeholders. "
                "EXPLAIN ANALYZE and concrete plan estimation require concrete parameter values, "
                "whereas mode='generic' on PostgreSQL 16+ can inspect generic plans without params."
            ),
            next_action=(
                "Either call explain_query with mode='generic' (PostgreSQL 16+), or inspect table "
                "columns via inspect_table and pass realistic values in params=[...]."
            ),
        )

    _, spans, percent_positions = _scan_sql_outside_literals(sql_text)
    percent_set = set(percent_positions)

    # Rebuild SQL in one linear pass replacing `%` -> `%%` and `$k` -> `%(pk)s`
    pieces: list[str] = []
    span_idx = 0
    pos = 0
    n = len(sql_text)
    while pos < n:
        if span_idx < len(spans) and pos == spans[span_idx][0]:
            _, end_pos, param_num = spans[span_idx]
            pieces.append(f"%(p{param_num})s")
            pos = end_pos
            span_idx += 1
        elif pos in percent_set:
            pieces.append("%%")
            pos += 1
        else:
            pieces.append(sql_text[pos])
            pos += 1

    param_dict = {f"p{k}": params[k - 1] for k in placeholders}
    return "".join(pieces), param_dict
