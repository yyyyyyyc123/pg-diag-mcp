#!/usr/bin/env python3
"""Deterministic e-commerce dataset generator for pg-diag-mcp.

Generates a skewed, realistic e-commerce workload inside PostgreSQL using
server-side `generate_series` and fixed PRNG seeds (`setseed`) for bit-level
reproducibility, followed by `VACUUM (FREEZE)` (NEVER `ANALYZE`), deterministic
planner-statistics import via PG 18 `pg_restore_*_stats`, and template freezing.

A missing reference stats file is a hard error unless `--skip-stats-import` or
`--bootstrap-reference-stats` is passed explicitly.

NOTE: the benchmark default scale will be reduced to 1-2M rows in batch 3.
The current `default` / `10m` preset creates 10,050,000 rows across 6 tables:
  - categories:       200
  - users:        500,000
  - products:      49,800
  - orders:     3,000,000
  - order_items:5,000,000
  - payments:   1,500,000
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Allow invoking script directly from repo root before editable install if needed
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import psycopg  # noqa: E402
from psycopg import sql  # noqa: E402

from pg_diag_mcp.bench.db_manager import (  # noqa: E402
    TemplateCloneManager,
    replace_dsn_dbname,
    validate_identifier,
)
from pg_diag_mcp.bench.stats_io import (  # noqa: E402
    export_stats_snapshot,
    restore_stats_file,
    save_stats_snapshot,
)


@dataclass(frozen=True)
class ScaleCounts:
    categories: int
    users: int
    products: int
    orders: int
    order_items: int
    payments: int

    @property
    def total_rows(self) -> int:
        return (
            self.categories
            + self.users
            + self.products
            + self.orders
            + self.order_items
            + self.payments
        )


SCALE_PRESETS: dict[str, ScaleCounts] = {
    "tiny": ScaleCounts(
        categories=20,
        users=1_000,
        products=480,
        orders=5_000,
        order_items=8_000,
        payments=2_000,
    ),
    "small": ScaleCounts(
        categories=50,
        users=20_000,
        products=4_950,
        orders=100_000,
        order_items=160_000,
        payments=50_000,
    ),
    "medium": ScaleCounts(
        categories=100,
        users=150_000,
        products=9_900,
        orders=700_000,
        order_items=1_100_000,
        payments=300_000,
    ),
    # Default 10M-row benchmark dataset (10,050,000 total rows)
    "default": ScaleCounts(
        categories=200,
        users=500_000,
        products=49_800,
        orders=3_000_000,
        order_items=5_000_000,
        payments=1_500_000,
    ),
}
SCALE_PRESETS["10m"] = SCALE_PRESETS["default"]


SCHEMA_DDL = """
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
CREATE EXTENSION IF NOT EXISTS hypopg;
CREATE EXTENSION IF NOT EXISTS pgstattuple;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS btree_gin;
CREATE EXTENSION IF NOT EXISTS btree_gist;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO mcp_readonly;
-- Never blanket-GRANT EXECUTE ON ALL FUNCTIONS: it would re-enable
-- pg_stat_statements_reset() for mcp_readonly (works even in READ ONLY transactions).
REVOKE EXECUTE ON FUNCTION pg_stat_statements_reset(oid, oid, bigint, boolean) FROM mcp_readonly;

CREATE UNLOGGED TABLE categories (
    id              integer PRIMARY KEY,
    slug            varchar(64) NOT NULL UNIQUE,
    department      varchar(32) NOT NULL,
    created_at      timestamptz NOT NULL
);

CREATE UNLOGGED TABLE users (
    id              bigint PRIMARY KEY,
    email           varchar(128) NOT NULL,
    phone           varchar(24) NOT NULL,
    country_code    char(2) NOT NULL,
    tier            varchar(16) NOT NULL,
    is_active       boolean NOT NULL,
    signup_source   varchar(24) NOT NULL,
    created_at      timestamptz NOT NULL
);

CREATE UNLOGGED TABLE products (
    id              bigint PRIMARY KEY,
    sku             varchar(40) NOT NULL,
    category_id     integer NOT NULL,
    merchant_id     integer NOT NULL,
    title           varchar(160) NOT NULL,
    price_cents     integer NOT NULL,
    stock_qty       integer NOT NULL,
    is_archived     boolean NOT NULL,
    attributes      jsonb NOT NULL,
    created_at      timestamptz NOT NULL
);

CREATE UNLOGGED TABLE orders (
    id                  bigint PRIMARY KEY,
    external_order_no   varchar(36) NOT NULL,
    user_id             bigint NOT NULL,
    merchant_id         integer NOT NULL,
    status              varchar(20) NOT NULL,
    channel             varchar(16) NOT NULL,
    currency            char(3) NOT NULL,
    total_cents         bigint NOT NULL,
    coupon_code         varchar(32),
    shipping_region     varchar(24) NOT NULL,
    metadata            jsonb NOT NULL,
    created_at          timestamptz NOT NULL,
    updated_at          timestamptz NOT NULL
);

CREATE UNLOGGED TABLE order_items (
    id              bigint PRIMARY KEY,
    order_id        bigint NOT NULL,
    product_id      bigint NOT NULL,
    quantity        smallint NOT NULL,
    unit_cents      integer NOT NULL,
    discount_cents  integer NOT NULL,
    created_at      timestamptz NOT NULL
);

CREATE UNLOGGED TABLE payments (
    id                  bigint PRIMARY KEY,
    order_id            bigint NOT NULL,
    provider            varchar(20) NOT NULL,
    provider_tx_ref     varchar(48) NOT NULL,
    status              varchar(16) NOT NULL,
    amount_cents        bigint NOT NULL,
    paid_at             timestamptz
);
"""

# Base baseline indexes: enough for PKs and standard joins, while intentionally
# leaving room for benchmark scenarios to inject missing/misordered/stale cases.
BASELINE_INDEXES_DDL = [
    "CREATE UNIQUE INDEX idx_users_email ON users (email)",
    "CREATE UNIQUE INDEX idx_products_sku ON products (sku)",
    "CREATE INDEX idx_products_category ON products (category_id)",
    "CREATE INDEX idx_order_items_order_id ON order_items (order_id)",
    "CREATE INDEX idx_payments_order_id ON payments (order_id)",
]


def recreate_target_db(admin_dsn: str, target_db: str) -> None:
    validate_identifier(target_db)
    mgr = TemplateCloneManager(admin_dsn=admin_dsn)
    mgr.unfreeze_template(target_db)
    mgr.terminate_connections(target_db)
    with psycopg.connect(admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(target_db))
        )
        cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db)))


def populate_tables(db_dsn: str, counts: ScaleCounts, logged: bool = True) -> None:
    """Populate e-commerce tables deterministically inside PostgreSQL."""
    t0 = time.monotonic()
    with psycopg.connect(db_dsn, autocommit=True) as conn, conn.cursor() as cur:
        print(f"[seed] Creating schema (total target rows: {counts.total_rows:,})...")
        cur.execute(SCHEMA_DDL)

        print(f"[seed] Populating categories ({counts.categories:,})...")
        cur.execute("SELECT setseed(0.101010)")
        cur.execute(
            """
            INSERT INTO categories (id, slug, department, created_at)
            SELECT
                g,
                'cat-' || lpad(g::text, 4, '0'),
                (ARRAY['electronics','apparel','home','books','grocery','sports','beauty','toys'])
                    [1 + mod(g, 8)],
                TIMESTAMPTZ '2024-01-01 00:00:00+00' + (g || ' hours')::interval
            FROM generate_series(1, %s) AS g
            """,
            (counts.categories,),
        )

        print(f"[seed] Populating users ({counts.users:,})...")
        cur.execute("SELECT setseed(0.202020)")
        cur.execute(
            """
            INSERT INTO users (
                id, email, phone, country_code, tier, is_active, signup_source, created_at
            )
            SELECT
                g,
                'user' || g || '@' ||
                    (ARRAY['gmail.com','outlook.com','yahoo.com','corp.io','shop.jp'])
                        [1 + mod(g, 5)],
                '+1' || lpad((1000000000::bigint + g)::text, 10, '0'),
                (ARRAY['US','US','US','JP','DE','GB','CA','SG','AU','FR'])
                    [1 + floor(random() * 10)::int],
                CASE
                    WHEN random() < 0.03 THEN 'enterprise'
                    WHEN random() < 0.18 THEN 'vip'
                    ELSE 'free'
                END,
                (random() > 0.08),
                (ARRAY['organic','ads_search','social','referral','partner'])
                    [1 + floor(random() * 5)::int],
                TIMESTAMPTZ '2024-01-01 00:00:00+00'
                    + (floor(random() * 63072000) || ' seconds')::interval
            FROM generate_series(1, %s) AS g
            """,
            (counts.users,),
        )

        print(f"[seed] Populating products ({counts.products:,})...")
        cur.execute("SELECT setseed(0.303030)")
        cur.execute(
            """
            INSERT INTO products (
                id, sku, category_id, merchant_id, title, price_cents,
                stock_qty, is_archived, attributes, created_at
            )
            SELECT
                g,
                'SKU-' || lpad(g::text, 8, '0'),
                1 + floor(pow(random(), 2) * %s)::int,
                1 + floor(pow(random(), 2.5) * 2000)::int,
                'Product ' || g || ' ' ||
                    (ARRAY['Pro','Lite','Max','Ultra','Air','Mini','Plus','Prime'])
                        [1 + mod(g, 8)] || ' Edition',
                500 + floor(random() * 199500)::int,
                floor(random() * 1000)::int,
                (random() < 0.06),
                jsonb_build_object(
                    'brand', 'brand_' || (1 + mod(g, 120)),
                    'weight_g', 100 + mod(g, 4500),
                    'fragile', (mod(g, 11) = 0)
                ),
                TIMESTAMPTZ '2024-01-01 00:00:00+00'
                    + (floor(random() * 63072000) || ' seconds')::interval
            FROM generate_series(1, %s) AS g
            """,
            (counts.categories, counts.products),
        )

        print(f"[seed] Populating orders ({counts.orders:,}) with power-law user skew...")
        cur.execute("SELECT setseed(0.424242)")
        cur.execute(
            """
            INSERT INTO orders (
                id, external_order_no, user_id, merchant_id, status, channel,
                currency, total_cents, coupon_code, shipping_region, metadata,
                created_at, updated_at
            )
            SELECT
                g,
                (100000000000::bigint + g)::text,
                1 + floor(pow(random(), 3) * %s)::bigint,
                1 + floor(pow(random(), 2.5) * 2000)::int,
                CASE
                    WHEN r_status < 0.78 THEN 'completed'
                    WHEN r_status < 0.88 THEN 'shipped'
                    WHEN r_status < 0.96 THEN 'cancelled'
                    WHEN r_status < 0.99 THEN 'pending'
                    ELSE 'disputed'
                END,
                (ARRAY['ios','android','web','mobile_web','api'])[1 + mod(g, 5)],
                (ARRAY['USD','USD','USD','JPY','EUR','GBP'])[1 + mod(g, 6)],
                1200 + floor(random() * 95000)::bigint,
                CASE WHEN random() < 0.15 THEN 'PROMO' || (1 + mod(g, 50)) ELSE NULL END,
                (ARRAY['us-east','us-west','ap-northeast','eu-central','ap-southeast'])
                    [1 + mod(g, 5)],
                jsonb_build_object(
                    'gift', (mod(g, 23) = 0),
                    'risk_score', mod(g, 100)
                ),
                ts,
                ts + ((60 + mod(g, 86400)) || ' seconds')::interval
            FROM (
                SELECT
                    g,
                    random() AS r_status,
                    TIMESTAMPTZ '2024-06-01 00:00:00+00'
                        + (floor(random() * 47304000) || ' seconds')::interval AS ts
                FROM generate_series(1, %s) AS g
            ) AS sub
            """,
            (counts.users, counts.orders),
        )

        print(f"[seed] Populating order_items ({counts.order_items:,})...")
        cur.execute("SELECT setseed(0.505050)")
        cur.execute(
            """
            INSERT INTO order_items (
                id, order_id, product_id, quantity, unit_cents, discount_cents, created_at
            )
            SELECT
                g,
                1 + mod(g - 1, %s)::bigint,
                1 + floor(pow(random(), 2.2) * %s)::bigint,
                (1 + mod(g, 4))::smallint,
                800 + floor(random() * 45000)::int,
                CASE WHEN mod(g, 7) = 0 THEN 200 ELSE 0 END,
                TIMESTAMPTZ '2024-06-01 00:00:00+00'
                    + (floor(random() * 47304000) || ' seconds')::interval
            FROM generate_series(1, %s) AS g
            """,
            (counts.orders, counts.products, counts.order_items),
        )

        print(f"[seed] Populating payments ({counts.payments:,})...")
        cur.execute("SELECT setseed(0.606060)")
        cur.execute(
            """
            INSERT INTO payments (
                id, order_id, provider, provider_tx_ref, status, amount_cents, paid_at
            )
            SELECT
                g,
                1 + mod(g - 1, %s)::bigint,
                (ARRAY['stripe','adyen','paypal','apple_pay'])[1 + mod(g, 4)],
                'TX-' || md5(g::text),
                CASE
                    WHEN r < 0.91 THEN 'captured'
                    WHEN r < 0.97 THEN 'failed'
                    ELSE 'refunded'
                END,
                1200 + floor(random() * 95000)::bigint,
                CASE
                    WHEN r < 0.91 THEN TIMESTAMPTZ '2024-06-01 00:05:00+00'
                        + (floor(random() * 47304000) || ' seconds')::interval
                    ELSE NULL
                END
            FROM (
                SELECT g, random() AS r
                FROM generate_series(1, %s) AS g
            ) AS sub
            """,
            (counts.orders, counts.payments),
        )

        if logged:
            print("[seed] Converting UNLOGGED tables to LOGGED for crash/snapshot safety...")
            for tbl in ("categories", "users", "products", "orders", "order_items", "payments"):
                cur.execute(sql.SQL("ALTER TABLE {} SET LOGGED").format(sql.Identifier(tbl)))

        print("[seed] Building baseline indexes...")
        for ddl in BASELINE_INDEXES_DDL:
            cur.execute(ddl)

    elapsed = time.monotonic() - t0
    print(f"[seed] Data generation finished in {elapsed:.1f}s.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seed deterministic e-commerce benchmark DB.")
    parser.add_argument(
        "--admin-dsn",
        default=os.environ.get(
            "PG_BENCH_ADMIN_DSN",
            "postgresql://bench_admin:bench_admin_pass@127.0.0.1:54329/postgres",
        ),
        help="Superuser/admin PostgreSQL DSN pointing to maintenance DB",
    )
    parser.add_argument(
        "--target-db",
        default="bench_template",
        help="Database name to create and seed (default: bench_template)",
    )
    parser.add_argument(
        "--scale",
        choices=sorted(SCALE_PRESETS.keys()),
        default=os.environ.get("PG_SEED_SCALE", "medium"),
        help=(
            "Row-count scale preset (default `medium` ~= 2.26M rows, the M2/M3 benchmark scale; "
            "`default`/`10m` = 10.05M rows)"
        ),
    )
    parser.add_argument(
        "--orders-rows",
        type=int,
        default=None,
        help="Optional explicit override for orders row count (scales related tables proportionally)",
    )
    parser.add_argument(
        "--keep-unlogged",
        action="store_true",
        help="Keep tables UNLOGGED for fastest local iteration (not recommended for Docker commit snapshots)",
    )
    parser.add_argument(
        "--no-freeze",
        action="store_true",
        help="Skip marking target-db as IS_TEMPLATE=true ALLOW_CONNECTIONS=false (still runs VACUUM FREEZE)",
    )
    parser.add_argument(
        "--stats-file",
        default=None,
        help="Path to reference stats JSON (defaults to data/reference_stats/ecommerce_<scale>.json)",
    )
    parser.add_argument(
        "--bootstrap-reference-stats",
        action="store_true",
        help=(
            "Reference-machine only: run ANALYZE on a temporary clone, export stats JSON to "
            "--stats-file, drop the temporary clone, and import those stats via pg_restore_*_stats."
        ),
    )
    parser.add_argument(
        "--skip-stats-import",
        action="store_true",
        help="Leave database with VACUUM (FREEZE) only and do not import reference stats.",
    )
    return parser.parse_args()


def resolve_counts(scale: str, orders_override: int | None) -> ScaleCounts:
    base = SCALE_PRESETS[scale]
    if orders_override is None:
        return base
    if orders_override < 100:
        raise ValueError("--orders-rows must be >= 100")
    ratio = orders_override / base.orders
    return ScaleCounts(
        categories=max(10, int(base.categories * min(ratio, 2.0))),
        users=max(100, int(base.users * ratio)),
        products=max(100, int(base.products * ratio)),
        orders=orders_override,
        order_items=max(orders_override, int(base.order_items * ratio)),
        payments=max(50, int(base.payments * ratio)),
    )


def _default_stats_path(scale: str) -> Path:
    canonical = "default" if scale == "10m" else scale
    return REPO_ROOT / "data" / "reference_stats" / f"ecommerce_{canonical}.json"


def verify_row_counts(target_dsn: str, counts: ScaleCounts) -> None:
    """Fail loudly if any seeded table does not hold exactly the requested row count."""
    expected = {
        "categories": counts.categories,
        "users": counts.users,
        "products": counts.products,
        "orders": counts.orders,
        "order_items": counts.order_items,
        "payments": counts.payments,
    }
    mismatches: list[str] = []
    with psycopg.connect(target_dsn, autocommit=True) as conn, conn.cursor() as cur:
        for table, want in expected.items():
            cur.execute(f"SELECT count(*) FROM public.{table}")
            row = cur.fetchone()
            got = int(row[0]) if row else -1
            if got != want:
                mismatches.append(f"{table}: expected {want:,}, got {got:,}")
    if mismatches:
        raise SystemExit("[seed] ERROR: row-count verification failed: " + "; ".join(mismatches))
    print(f"[seed] Row counts verified ({sum(expected.values()):,} rows).")


def main() -> None:
    args = parse_args()
    counts = resolve_counts(args.scale, args.orders_rows)
    recreate_target_db(args.admin_dsn, args.target_db)
    target_dsn = replace_dsn_dbname(args.admin_dsn, args.target_db)
    populate_tables(target_dsn, counts=counts, logged=not args.keep_unlogged)
    verify_row_counts(target_dsn, counts)

    # Step 1: Strictly VACUUM (FREEZE) ONLY — NEVER execute ANALYZE on target_db!
    print("[seed] Running VACUUM (FREEZE) (without ANALYZE)...")
    with psycopg.connect(target_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("VACUUM (FREEZE)")
        cur.execute("CHECKPOINT")

    mgr = TemplateCloneManager(admin_dsn=args.admin_dsn)
    stats_path = Path(args.stats_file) if args.stats_file else _default_stats_path(args.scale)

    # Step 2: Reference-machine stats bootstrap OR deterministic stats restore
    if args.bootstrap_reference_stats:
        print(f"[seed] Bootstrapping reference stats via temporary clone -> {stats_path}...")
        mgr.freeze_as_template(args.target_db, run_vacuum_freeze=False)
        with mgr.isolated_trial_db(
            template_db=args.target_db, prefix="ref_stats_gen"
        ) as temp_clone:
            with psycopg.connect(temp_clone.admin_dsn, autocommit=True) as c, c.cursor() as cur:
                cur.execute("ANALYZE")
            snap = export_stats_snapshot(temp_clone.admin_dsn)
            save_stats_snapshot(snap, stats_path)
        mgr.unfreeze_template(args.target_db)

    if not args.skip_stats_import:
        if stats_path.is_file():
            print(f"[seed] Restoring deterministic planner stats from {stats_path}...")
            restored = restore_stats_file(target_dsn, stats_path, clear_existing=True)
            print(
                f"[seed] Restored {restored['restored_relations']} relation stats and "
                f"{restored['restored_attributes']} attribute stats."
            )
        else:
            # Hard failure: a template without pg_statistic silently breaks reproducibility.
            raise SystemExit(
                f"[seed] ERROR: Reference stats file not found at {stats_path}. "
                "Run with --bootstrap-reference-stats on the reference machine to create it, "
                "or pass --skip-stats-import explicitly if you really want a stats-less database."
            )

    # Step 3: Lock template database (run_vacuum_freeze=False so restored stats stay untouched!)
    if not args.no_freeze:
        print(f"[seed] Locking '{args.target_db}' with IS_TEMPLATE=true...")
        mgr.freeze_as_template(args.target_db, run_vacuum_freeze=False)

    print(
        f"[seed] Ready: db='{args.target_db}', total_rows={counts.total_rows:,}, "
        f"frozen_template={not args.no_freeze}, stats_file={stats_path}"
    )


if __name__ == "__main__":
    main()
