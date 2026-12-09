"""Live integration tests against PostgreSQL 18.7 + source-built HypoPG + pgstattuple.

When `REQUIRE_LIVE=1` is set, `tests/conftest.py` converts ANY skipped test into a hard
failure, ensuring CI and milestone sign-offs run every test against the live PG 18 container.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

import psycopg
import pytest

from pg_diag_mcp.bench.db_manager import ClonedDatabase, TemplateCloneManager
from pg_diag_mcp.bench.stats_io import (
    clear_tables_stats,
    export_stats_snapshot,
    restore_stats_snapshot,
)
from pg_diag_mcp.config import ServerConfig
from pg_diag_mcp.server import DiagnosticService

ADMIN_DSN = os.environ.get(
    "PG_BENCH_ADMIN_DSN",
    "postgresql://bench_admin:bench_admin_pass@127.0.0.1:54329/postgres",
)
RO_BASE_DSN = os.environ.get(
    "PG_DIAG_DSN",
    "postgresql://mcp_readonly:mcp_readonly_pass@127.0.0.1:54329/postgres",
)


def _live_pg18_template_ready() -> tuple[bool, str]:
    try:
        with psycopg.connect(ADMIN_DSN, connect_timeout=2, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("SHOW server_version_num")
                ver = int(cur.fetchone()[0])
                if ver < 180000:
                    return False, f"Expected PostgreSQL 18+, found server_version_num={ver}"
                cur.execute("SELECT 1 FROM pg_database WHERE datname = 'bench_template'")
                if cur.fetchone() is None:
                    return False, "bench_template database not found"
                return True, "ok"
    except Exception as exc:
        return False, str(exc)


_READY, _REASON = _live_pg18_template_ready()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _READY,
        reason=f"Live PostgreSQL 18 bench_template unavailable: {_REASON}",
    ),
]


@pytest.fixture(scope="module")
def cloned_pg18_db() -> Iterator[ClonedDatabase]:
    mgr = TemplateCloneManager(admin_dsn=ADMIN_DSN, readonly_base_dsn=RO_BASE_DSN)
    with mgr.isolated_trial_db(template_db="bench_template", prefix="it_pg18") as cloned:
        yield cloned


def test_live_pg18_version_and_required_extensions(cloned_pg18_db: ClonedDatabase) -> None:
    with psycopg.connect(cloned_pg18_db.readonly_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW server_version_num")
            ver_num = int(cur.fetchone()[0])
            assert 180000 <= ver_num < 190000, f"Expected PG 18.x, got {ver_num}"

            cur.execute("SELECT extname, extversion FROM pg_extension")
            exts = dict(cur.fetchall())
            for required in ("pg_stat_statements", "hypopg", "pgstattuple", "pg_trgm"):
                assert required in exts, f"Missing extension {required!r} in {exts}"


def test_live_mcp_readonly_hypopg_virtual_index_in_read_only_transaction(
    cloned_pg18_db: ClonedDatabase,
) -> None:
    """Prove `mcp_readonly` can create a virtual index inside `BEGIN READ ONLY` and EXPLAIN picks it."""
    with psycopg.connect(cloned_pg18_db.readonly_dsn, autocommit=True) as ro_conn:
        with ro_conn.cursor() as cur:
            cur.execute("SELECT current_user")
            assert cur.fetchone()[0] == "mcp_readonly"

            cur.execute("BEGIN READ ONLY")
            try:
                cur.execute("SHOW transaction_read_only")
                assert cur.fetchone()[0] == "on"

                cur.execute(
                    "SELECT indexrelid, indexname FROM hypopg_create_index(%s)",
                    ("CREATE INDEX idx_ro_tx_orders_user ON orders (user_id)",),
                )
                created = cur.fetchone()
                assert created is not None
                hypo_name = str(created[1])

                cur.execute(
                    "EXPLAIN (COSTS, FORMAT JSON) "
                    "SELECT id, total_cents FROM orders WHERE user_id = 42"
                )
                explain_json = cur.fetchone()[0]
                plan_str = json.dumps(explain_json)
                assert hypo_name in plan_str, (
                    f"Expected planner to choose virtual index {hypo_name!r}, plan={plan_str}"
                )

                cur.execute("SELECT hypopg_reset()")
            finally:
                cur.execute("ROLLBACK")


def test_live_explain_generic_plan_without_params(cloned_pg18_db: ClonedDatabase) -> None:
    """Prove parameterless `EXPLAIN (GENERIC_PLAN)` succeeds on `$1` queries as `mcp_readonly`."""
    svc = DiagnosticService(ServerConfig(dsn=cloned_pg18_db.readonly_dsn))
    try:
        res = svc.explain_query(
            sql="SELECT id, total_cents FROM orders WHERE user_id = $1",
            mode="generic",
        )
        assert res["ok"] is True, f"generic explain failed: {res}"
        assert res["plan"]["summary_metrics"]["mode"] == "generic"
        assert res["placeholders"] == ["$1"]
    finally:
        svc.close()


def test_live_explain_with_bound_params(cloned_pg18_db: ClonedDatabase) -> None:
    """Prove parameterized `EXPLAIN` with bound `params` succeeds on PG 18 as `mcp_readonly`."""
    svc = DiagnosticService(ServerConfig(dsn=cloned_pg18_db.readonly_dsn))
    try:
        res = svc.explain_query(
            sql="SELECT id, total_cents FROM orders WHERE user_id = $1 AND status = $2",
            mode="analyze",
            params=[42, "completed"],
        )
        assert res["ok"] is True, f"bound-param explain failed: {res}"
        assert res["plan"]["summary_metrics"]["mode"] == "analyze"
        assert res["plan"]["summary_metrics"]["total_shared_buffers"] > 0
    finally:
        svc.close()


def test_live_pg18_stats_export_clear_and_restore(cloned_pg18_db: ClonedDatabase) -> None:
    """Prove `pg_restore_relation_stats` & `pg_restore_attribute_stats` reproduce exact plans.

    Round-trip: export -> clear -> restore -> export again must be byte-identical, and the
    planner must produce the identical plan (node type, row estimate, total cost).
    """
    probe_sql = "SELECT id, email FROM users WHERE tier = 'vip' AND country_code = 'JP'"

    def _plan_signature(dsn: str) -> tuple[str, float, float]:
        with psycopg.connect(dsn, autocommit=True) as c, c.cursor() as k:
            k.execute(f"EXPLAIN (COSTS, FORMAT JSON) {probe_sql}")
            root = k.fetchone()[0][0]["Plan"]
            return (str(root["Node Type"]), float(root["Plan Rows"]), float(root["Total Cost"]))

    mgr = TemplateCloneManager(admin_dsn=ADMIN_DSN, readonly_base_dsn=RO_BASE_DSN)
    with mgr.isolated_trial_db(template_db="bench_template", prefix="it_stats") as stats_db:
        snap = export_stats_snapshot(stats_db.admin_dsn, target_tables=["categories", "users"])
        assert len(snap["relations"]) >= 2
        assert len(snap["attributes"]) >= 4
        plan_before = _plan_signature(stats_db.admin_dsn)

        with psycopg.connect(stats_db.admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
            clear_tables_stats(cur, [("public", "categories"), ("public", "users")])
            cur.execute(
                "SELECT count(*) FROM pg_stats WHERE schemaname = 'public' AND tablename = 'users'"
            )
            assert cur.fetchone()[0] == 0

        restored = restore_stats_snapshot(stats_db.admin_dsn, snap, clear_existing=True)
        assert restored["restored_relations"] == len(snap["relations"])
        assert restored["restored_attributes"] == len(snap["attributes"])

        # 1. Values must round-trip exactly (not just row counts)
        snap_after = export_stats_snapshot(
            stats_db.admin_dsn, target_tables=["categories", "users"]
        )
        assert json.dumps(snap_after, sort_keys=True) == json.dumps(snap, sort_keys=True)

        # 2. Planner output must be identical
        assert _plan_signature(stats_db.admin_dsn) == plan_before


def test_live_mcp_readonly_privileges_are_minimal(cloned_pg18_db: ClonedDatabase) -> None:
    """Layer-1 boundary: mcp_readonly must NOT be able to wipe pg_stat_statements evidence.

    pg_stat_statements_reset() clears shared memory and is not blocked by READ ONLY
    transactions, so the database role itself must lack EXECUTE on it. pgstattuple_approx
    (counter-independent bloat metric) must remain usable via pg_stat_scan_tables.
    """
    with psycopg.connect(cloned_pg18_db.readonly_dsn, autocommit=True) as ro_conn:
        with ro_conn.cursor() as cur:
            cur.execute(
                "SELECT has_function_privilege("
                "'mcp_readonly', 'pg_stat_statements_reset(oid,oid,bigint,boolean)', 'EXECUTE')"
            )
            assert cur.fetchone()[0] is False

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                cur.execute("SELECT pg_stat_statements_reset()")

        with ro_conn.cursor() as cur:
            cur.execute("BEGIN READ ONLY")
            try:
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    cur.execute("SELECT pg_stat_statements_reset()")
            finally:
                cur.execute("ROLLBACK")

        with ro_conn.cursor() as cur:
            cur.execute("SELECT dead_tuple_percent FROM pgstattuple_approx('orders'::regclass)")
            assert cur.fetchone() is not None


def test_live_pg18_all_seven_tools_and_readonly_boundary(
    cloned_pg18_db: ClonedDatabase,
) -> None:
    # 1. Replay a parameterized workload query so pg_stat_statements captures `$1`
    with psycopg.connect(cloned_pg18_db.admin_dsn, autocommit=True) as admin_conn:
        with admin_conn.cursor() as cur:
            cur.execute("SELECT id, total_cents FROM orders WHERE user_id = %s", (42,))

    # 2. Verify Layer-1 database role (`mcp_readonly`) rejects DDL/DML at PG level
    with psycopg.connect(cloned_pg18_db.readonly_dsn, autocommit=True) as ro_conn:
        with ro_conn.cursor() as cur:
            with pytest.raises(psycopg.Error):
                cur.execute("CREATE TABLE should_fail (id int)")
            with pytest.raises(psycopg.Error):
                cur.execute("DELETE FROM categories WHERE id = 1")

    svc = DiagnosticService(ServerConfig(dsn=cloned_pg18_db.readonly_dsn))
    try:
        ov = svc.db_overview()
        assert ov["ok"] is True
        assert ov["pg_major_version"] == 18
        assert ov["extensions"]["hypopg"]["installed"] is True
        assert ov["extensions"]["pgstattuple"]["installed"] is True

        slow = svc.find_slow_queries(page_size=5)
        assert slow["ok"] is True
        assert slow["returned_count"] >= 1
        qid = slow["queries"][0]["query_id"]

        ctx = svc.get_query_context(query_id=qid, auto_sample=True)
        assert ctx["ok"] is True, f"get_query_context failed: {ctx}"

        auto_exp = svc.explain_query(
            sql="SELECT id, total_cents FROM orders WHERE user_id = $1",
            mode="estimate",
            auto_sample=True,
        )
        assert auto_exp["ok"] is True
        assert auto_exp["sampling"] == "pg_stats_auto_sample"

        fb_exp = svc.explain_query(
            sql="SELECT id FROM orders ORDER BY id LIMIT $1",
            mode="estimate",
            auto_sample=True,
        )
        assert fb_exp["ok"] is True
        assert fb_exp["sampling"] == "fallback_generic"

        tbl = svc.inspect_table("orders", detail="full")
        assert tbl["ok"] is True
        assert tbl["tuple_and_stats_health"]["has_pg_stats"] is True

        sim = svc.simulate_indexes(
            sql="SELECT id, total_cents FROM orders WHERE user_id = 42",
            index_ddls=["CREATE INDEX idx_sim_orders_user ON orders (user_id)"],
        )
        assert sim["ok"] is True
        assert sim["cost_comparison"]["any_hypothetical_index_used"] is True

        cmp_res = svc.compare_queries(
            original_sql="SELECT id, email FROM users WHERE lower(email) = lower('user42@yahoo.com') AND id + 0 = 42",
            rewritten_sql="SELECT id, email FROM users WHERE email = 'user42@yahoo.com' AND id = 42",
        )
        assert cmp_res["ok"] is True
        assert cmp_res["equivalence"]["results_identical"] is True
    finally:
        svc.close()


def test_live_batch2_numeric_trim_scale_and_warmup(cloned_pg18_db: ClonedDatabase) -> None:
    """Prove PG 18 `compare_queries` treats `12.50 == 12.5` and `5 == 5.0` as equivalent."""
    svc = DiagnosticService(ServerConfig(dsn=cloned_pg18_db.readonly_dsn))
    try:
        # Named columns + mixed int4/numeric + trailing zeros + 100.00 vs 100
        res_named = svc.compare_queries(
            original_sql="SELECT 12.50::numeric AS price, 5::int4 AS qty, 100.00::numeric AS hund",
            rewritten_sql="SELECT 12.5::numeric AS price, 5.0::numeric AS qty, 100::numeric AS hund",
        )
        assert res_named["ok"] is True
        assert res_named["equivalence"]["results_identical"] is True
        assert res_named["performance_delta"]["wall_time_indicative_only"] is True
        assert res_named["performance_delta"]["primary_metric"] == "shared_buffers"

        # Unnamed duplicate `?column?` projections + float8 column exercising in-memory Decimal path
        res_unnamed = svc.compare_queries(
            original_sql="SELECT 12.50::numeric, 5::numeric, 100.00::numeric, 1.0::float8",
            rewritten_sql="SELECT 12.5::numeric, 5.0::numeric, 100::numeric, 1.0000001::float8",
        )
        assert res_unnamed["ok"] is True
        assert res_unnamed["equivalence"]["results_identical"] is True
    finally:
        svc.close()


def test_live_batch2_pgstattuple_stale_signals_and_profile_d_union(
    cloned_pg18_db: ClonedDatabase,
) -> None:
    """Verify live `pgstattuple_approx`, 3-signal freshness on imported stats, and A==D union."""
    cfg_a = ServerConfig(
        dsn=cloned_pg18_db.readonly_dsn,
        ablation_profile="A",
        overview_bloat_top_n=2,
        full_char_budget=100_000,
    )
    cfg_d = ServerConfig(
        dsn=cloned_pg18_db.readonly_dsn,
        ablation_profile="D",
        overview_bloat_top_n=2,
        full_char_budget=100_000,
    )
    svc_a = DiagnosticService(cfg_a)
    svc_d = DiagnosticService(cfg_d)
    try:
        ov_a = svc_a.db_overview(detail="summary")
        assert ov_a["ok"] is True
        # Top 2 largest tables probed with pgstattuple_approx; 3rd untouched table skipped
        assert ov_a["top_tables"][0]["pgstattuple_approx"]["ok"] is True
        assert ov_a["top_tables"][1]["pgstattuple_approx"]["ok"] is True
        assert "pgstattuple_approx" not in ov_a["top_tables"][2]
        # Imported stats have last_analyze=NULL yet must NOT be falsely flagged stale!
        assert ov_a["tables_needing_attention"] == []

        tbl_a = svc_a.inspect_table("orders", detail="full")
        assert tbl_a["ok"] is True
        health = tbl_a["tuple_and_stats_health"]
        assert health["last_analyze_at"] is None
        assert health["has_pg_stats"] is True
        assert health["stats_potentially_stale"] is False
        assert health["pgstattuple_approx"]["ok"] is True

        # Live union check: A.inspect_table == union of D's 4 table tools
        env = {"ok", "detail", "truncated", "next_cursor", "char_budget"}
        strip = lambda d: {k: v for k, v in d.items() if k not in env}  # noqa: E731
        tbl_d_union = {
            **strip(svc_d.get_table_size_and_health("orders", detail="full")),
            **strip(svc_d.get_table_schema("orders", detail="full")),
            **strip(svc_d.get_table_indexes("orders", detail="full")),
            **strip(svc_d.get_table_column_stats("orders", detail="full")),
        }
        assert strip(tbl_a) == tbl_d_union
    finally:
        svc_a.close()
        svc_d.close()


def test_live_stale_signal_uses_measured_tuples_not_clone_counters() -> None:
    """Regression: pgstat counters are clone deltas (UPDATE never bumps n_live_tup).

    - UPDATE-only bloat must NOT raise `reltuples_measured_divergence`, and the reported
      dead-tuple % must come from `pgstattuple_approx`, not from the 0-based counters.
    - A bulk INSERT growing the table by >50% after stats import MUST raise it.
    """
    mgr = TemplateCloneManager(admin_dsn=ADMIN_DSN, readonly_base_dsn=RO_BASE_DSN)
    with mgr.isolated_trial_db(template_db="bench_template", prefix="it_stale") as cloned:
        cfg = ServerConfig(dsn=cloned.readonly_dsn, ablation_profile="A", full_char_budget=100_000)

        with psycopg.connect(cloned.admin_dsn, autocommit=True) as admin:
            admin.execute("UPDATE orders SET updated_at = updated_at WHERE id % 4 = 0")
        svc = DiagnosticService(cfg)
        try:
            health = svc.inspect_table("orders", detail="full")["tuple_and_stats_health"]
            assert health["n_live_tup"] == 0  # proves counters are clone deltas
            assert health["n_dead_tup"] > 0
            assert health["divergence_basis"] == "pgstattuple_approx"
            assert "reltuples_measured_divergence" not in health["stale_stats_signals"]
            assert health["dead_tuple_pct_source"] == "pgstattuple_approx"
            assert 5.0 < health["dead_tuple_pct"] < 60.0
        finally:
            svc.close()

        with psycopg.connect(cloned.admin_dsn, autocommit=True) as admin:
            admin.execute(
                """
                INSERT INTO orders
                SELECT id + (SELECT max(id) FROM orders), external_order_no, user_id,
                       merchant_id, status, channel, currency, total_cents, coupon_code,
                       shipping_region, metadata, created_at, updated_at
                FROM orders
                WHERE id % 10 < 7
                """
            )
        svc = DiagnosticService(cfg)
        try:
            health = svc.inspect_table("orders", detail="full")["tuple_and_stats_health"]
            assert "reltuples_measured_divergence" in health["stale_stats_signals"]
            assert health["stats_potentially_stale"] is True
        finally:
            svc.close()


def test_live_both_layers_refuse_select_into_and_host_functions(
    cloned_pg18_db: ClonedDatabase,
) -> None:
    """Defence in depth, each layer on its own.

    Layer 1 (PostgreSQL: READ ONLY transaction + mcp_readonly) refuses SELECT ... INTO and the
    file functions even when the SQL guard misses them. Layer 2 (the sqlglot guard) refuses them
    before they reach the database, and also covers what layer 1 lets through: a non-transactional
    logical message writes WAL that ROLLBACK does not undo.
    """
    with psycopg.connect(cloned_pg18_db.readonly_dsn, autocommit=True) as conn, conn.cursor() as cur:
        for sql, err in [
            ("SELECT id INTO t_copy FROM orders LIMIT 1", psycopg.errors.ReadOnlySqlTransaction),
            ("SELECT pg_stat_file('postgresql.conf')", psycopg.errors.InsufficientPrivilege),
            ("SELECT count(*) FROM pg_ls_logdir()", psycopg.errors.InsufficientPrivilege),
        ]:
            cur.execute("BEGIN READ ONLY")
            try:
                with pytest.raises(err):
                    cur.execute(sql)
            finally:
                cur.execute("ROLLBACK")

        # What layer 1 alone does not stop, so layer 2 must: WAL written outside the transaction.
        cur.execute("BEGIN READ ONLY")
        try:
            cur.execute("SELECT pg_logical_emit_message(false, 'pg-diag-mcp-test', 'x')")
            assert cur.fetchone()[0] is not None
        finally:
            cur.execute("ROLLBACK")

    svc = DiagnosticService(ServerConfig(dsn=cloned_pg18_db.readonly_dsn))
    try:
        for sql, code in [
            ("SELECT id INTO t_copy FROM orders", "SQL_FORBIDDEN_STATEMENT_TYPE"),
            ("SELECT pg_stat_file('postgresql.conf')", "SQL_FORBIDDEN_FUNCTION"),
            ("SELECT pg_logical_emit_message(false, 'p', 'x')", "SQL_FORBIDDEN_FUNCTION"),
            ("SELECT pg_notify('c', 'x')", "SQL_FORBIDDEN_FUNCTION"),
        ]:
            for mode in ("estimate", "analyze"):
                res = svc.explain_query(sql=sql, mode=mode)
                assert res["ok"] is False and res["error"]["error_code"] == code, (sql, mode, res)
            raw = svc.execute_sql(sql)
            assert raw["ok"] is False, (sql, raw)
    finally:
        svc.close()
