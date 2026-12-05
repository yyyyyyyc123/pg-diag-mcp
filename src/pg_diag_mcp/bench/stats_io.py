"""Deterministic PostgreSQL 18 planner statistics export, clear, and restore utilities.

Why this module exists:
PostgreSQL's `ANALYZE` uses reservoir random sampling whose seed cannot be locked via SQL
`setseed()`, causing `pg_statistic` histograms/MCVs (and consequently execution plans) to
drift slightly across machines or re-seeds.

PostgreSQL 18 introduces `pg_restore_relation_stats()`, `pg_restore_attribute_stats()`,
`pg_clear_relation_stats()`, and `pg_clear_attribute_stats()`. We export statistics once on
a reference machine into version-controlled JSON files (both global template stats and
per-scenario custom stats) and restore them after `VACUUM (FREEZE)` without running `ANALYZE`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row


def export_stats_snapshot(
    dsn: str,
    *,
    schemas: Sequence[str] = ("public",),
    target_tables: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Export deterministic `pg_class` relation stats and `pg_stats` attribute stats to a dict."""
    schema_list = list(schemas)
    table_filter = list(target_tables) if target_tables is not None else None

    with psycopg.connect(dsn, autocommit=True, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW server_version_num")
            ver_row = cur.fetchone() or {}
            version_num = int(ver_row.get("server_version_num", 180000))
            if version_num < 180000:
                raise RuntimeError(
                    f"Statistics export/restore requires PostgreSQL 18+ (got {version_num})."
                )

            if table_filter is not None:
                # Include target tables AND all indexes belonging to those target tables
                cur.execute(
                    """
                    SELECT
                        n.nspname AS schemaname,
                        c.relname AS relname,
                        c.relkind::text AS relkind,
                        c.relpages::int4 AS relpages,
                        c.reltuples::float4 AS reltuples,
                        c.relallvisible::int4 AS relallvisible,
                        c.relallfrozen::int4 AS relallfrozen
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = ANY(%s)
                      AND (
                          (c.relkind IN ('r', 'p', 'm') AND c.relname = ANY(%s))
                          OR (
                              c.relkind = 'i'
                              AND EXISTS (
                                  SELECT 1
                                  FROM pg_index ix
                                  JOIN pg_class tc ON tc.oid = ix.indrelid
                                  WHERE ix.indexrelid = c.oid
                                    AND tc.relname = ANY(%s)
                              )
                          )
                      )
                    ORDER BY n.nspname, c.relkind DESC, c.relname
                    """,
                    (schema_list, table_filter, table_filter),
                )
            else:
                cur.execute(
                    """
                    SELECT
                        n.nspname AS schemaname,
                        c.relname AS relname,
                        c.relkind::text AS relkind,
                        c.relpages::int4 AS relpages,
                        c.reltuples::float4 AS reltuples,
                        c.relallvisible::int4 AS relallvisible,
                        c.relallfrozen::int4 AS relallfrozen
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = ANY(%s)
                      AND c.relkind IN ('r', 'p', 'm', 'i')
                    ORDER BY n.nspname, c.relkind DESC, c.relname
                    """,
                    (schema_list,),
                )
            rel_rows = cur.fetchall()

            if table_filter is not None:
                cur.execute(
                    """
                    SELECT
                        schemaname,
                        tablename AS relname,
                        attname,
                        inherited,
                        null_frac::float4 AS null_frac,
                        avg_width::int4 AS avg_width,
                        n_distinct::float4 AS n_distinct,
                        most_common_vals::text AS most_common_vals,
                        most_common_freqs::float4[] AS most_common_freqs,
                        histogram_bounds::text AS histogram_bounds,
                        correlation::float4 AS correlation,
                        most_common_elems::text AS most_common_elems,
                        most_common_elem_freqs::float4[] AS most_common_elem_freqs,
                        elem_count_histogram::float4[] AS elem_count_histogram
                    FROM pg_stats
                    WHERE schemaname = ANY(%s)
                      AND tablename = ANY(%s)
                    ORDER BY schemaname, tablename, attname, inherited
                    """,
                    (schema_list, table_filter),
                )
            else:
                cur.execute(
                    """
                    SELECT
                        schemaname,
                        tablename AS relname,
                        attname,
                        inherited,
                        null_frac::float4 AS null_frac,
                        avg_width::int4 AS avg_width,
                        n_distinct::float4 AS n_distinct,
                        most_common_vals::text AS most_common_vals,
                        most_common_freqs::float4[] AS most_common_freqs,
                        histogram_bounds::text AS histogram_bounds,
                        correlation::float4 AS correlation,
                        most_common_elems::text AS most_common_elems,
                        most_common_elem_freqs::float4[] AS most_common_elem_freqs,
                        elem_count_histogram::float4[] AS elem_count_histogram
                    FROM pg_stats
                    WHERE schemaname = ANY(%s)
                    ORDER BY schemaname, tablename, attname, inherited
                    """,
                    (schema_list,),
                )
            attr_rows = cur.fetchall()

    relations = [
        {
            "schemaname": str(r["schemaname"]),
            "relname": str(r["relname"]),
            "relkind": str(r["relkind"]),
            "relpages": int(r["relpages"]),
            "reltuples": float(r["reltuples"]),
            "relallvisible": int(r["relallvisible"]),
            "relallfrozen": int(r["relallfrozen"]),
        }
        for r in rel_rows
    ]

    attributes: list[dict[str, Any]] = []
    for a in attr_rows:
        entry: dict[str, Any] = {
            "schemaname": str(a["schemaname"]),
            "relname": str(a["relname"]),
            "attname": str(a["attname"]),
            "inherited": bool(a["inherited"]),
            "null_frac": float(a["null_frac"]),
            "avg_width": int(a["avg_width"]),
            "n_distinct": float(a["n_distinct"]),
        }
        for opt_text_key in ("most_common_vals", "histogram_bounds", "most_common_elems"):
            if a.get(opt_text_key) is not None:
                entry[opt_text_key] = str(a[opt_text_key])
        for opt_arr_key in (
            "most_common_freqs",
            "most_common_elem_freqs",
            "elem_count_histogram",
        ):
            if a.get(opt_arr_key) is not None:
                entry[opt_arr_key] = [float(x) for x in a[opt_arr_key]]
        if a.get("correlation") is not None:
            entry["correlation"] = float(a["correlation"])
        attributes.append(entry)

    return {
        "format_version": 1,
        "source_pg_version_num": version_num,
        "scope": "tables" if table_filter is not None else "schemas",
        "schemas": schema_list,
        "target_tables": table_filter,
        "relations": relations,
        "attributes": attributes,
    }


def save_stats_snapshot(snapshot: dict[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(snapshot, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_stats_snapshot(path: str | Path) -> dict[str, Any]:
    in_path = Path(path)
    return json.loads(in_path.read_text(encoding="utf-8"))


def clear_tables_stats(
    cur: psycopg.Cursor[Any],
    tables: Sequence[tuple[str, str]],
) -> None:
    """Clear existing relation & attribute statistics for `(schemaname, relname)` pairs on PG 18."""
    for schema_name, table_name in tables:
        cur.execute(
            """
            SELECT a.attname
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = %s
              AND c.relname = %s
              AND a.attnum > 0
              AND NOT a.attisdropped
            ORDER BY a.attnum
            """,
            (schema_name, table_name),
        )
        cols = [r[0] if not isinstance(r, dict) else r["attname"] for r in cur.fetchall()]
        for col_name in cols:
            for inh in (False, True):
                cur.execute(
                    "SELECT pg_catalog.pg_clear_attribute_stats("
                    "schemaname => %s, relname => %s, attname => %s, inherited => %s)",
                    (schema_name, table_name, col_name, inh),
                )
        # Clear relation stats on the table and its indexes
        cur.execute(
            """
            SELECT ic.relname
            FROM pg_index ix
            JOIN pg_class tc ON tc.oid = ix.indrelid
            JOIN pg_namespace n ON n.oid = tc.relnamespace
            JOIN pg_class ic ON ic.oid = ix.indexrelid
            WHERE n.nspname = %s AND tc.relname = %s
            """,
            (schema_name, table_name),
        )
        idx_names = [r[0] if not isinstance(r, dict) else r["relname"] for r in cur.fetchall()]
        for idx_name in idx_names:
            cur.execute(
                "SELECT pg_catalog.pg_clear_relation_stats(schemaname => %s, relname => %s)",
                (schema_name, idx_name),
            )
        cur.execute(
            "SELECT pg_catalog.pg_clear_relation_stats(schemaname => %s, relname => %s)",
            (schema_name, table_name),
        )


def _capture_unlisted_index_stats(
    cur: psycopg.Cursor[Any],
    base_tables: Sequence[tuple[str, str]],
    relations: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    listed = {(str(r["schemaname"]), str(r["relname"])) for r in relations}
    out: list[dict[str, Any]] = []
    for schema_name, table_name in base_tables:
        cur.execute(
            """
            SELECT n.nspname, ic.relname, ic.relpages::int4, ic.reltuples::float4,
                   ic.relallvisible::int4, ic.relallfrozen::int4
            FROM pg_index ix
            JOIN pg_class tc ON tc.oid = ix.indrelid
            JOIN pg_namespace n ON n.oid = tc.relnamespace
            JOIN pg_class ic ON ic.oid = ix.indexrelid
            WHERE n.nspname = %s AND tc.relname = %s
            """,
            (schema_name, table_name),
        )
        for r in cur.fetchall():
            vals = list(r.values()) if isinstance(r, dict) else list(r)
            if (str(vals[0]), str(vals[1])) in listed:
                continue
            out.append(
                {
                    "schemaname": str(vals[0]),
                    "relname": str(vals[1]),
                    "relkind": "i",
                    "relpages": int(vals[2]),
                    "reltuples": float(vals[3]),
                    "relallvisible": int(vals[4]),
                    "relallfrozen": int(vals[5]),
                }
            )
    return out


def _restore_on_cursor(
    cur: psycopg.Cursor[Any],
    snapshot: dict[str, Any],
    *,
    clear_existing: bool = True,
    skip_missing_relations: bool = False,
) -> dict[str, int]:
    cur.execute("SHOW server_version_num")
    ver_row = cur.fetchone()
    ver_val = int(ver_row["server_version_num"] if isinstance(ver_row, dict) else ver_row[0])
    if ver_val < 180000:
        raise RuntimeError(
            f"pg_restore_relation_stats / pg_restore_attribute_stats require PostgreSQL 18+ (got {ver_val})."
        )

    source_version = int(snapshot.get("source_pg_version_num") or ver_val)
    relations: list[dict[str, Any]] = list(snapshot.get("relations") or [])
    attributes: list[dict[str, Any]] = list(snapshot.get("attributes") or [])
    skipped_relations = 0

    if skip_missing_relations:
        # Scenario setups may DROP baseline indexes; their snapshot entries no longer apply.
        cur.execute(
            """
            SELECT n.nspname, c.relname
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE c.relkind IN ('r', 'p', 'm', 'i')
            """
        )
        existing = {
            (str(r["nspname"]), str(r["relname"])) if isinstance(r, dict) else (str(r[0]), str(r[1]))
            for r in cur.fetchall()
        }
        kept = [r for r in relations if (str(r["schemaname"]), str(r["relname"])) in existing]
        skipped_relations = len(relations) - len(kept)
        relations = kept
        attributes = [
            a for a in attributes if (str(a["schemaname"]), str(a["relname"])) in existing
        ]

    if clear_existing:
        base_tables = sorted(
            {
                (str(r["schemaname"]), str(r["relname"]))
                for r in relations
                if r.get("relkind") in {"r", "p", "m", None}
            }
            | {(str(a["schemaname"]), str(a["relname"])) for a in attributes}
        )
        if base_tables:
            preserved = _capture_unlisted_index_stats(cur, base_tables, relations)
            clear_tables_stats(cur, base_tables)
            # Indexes created after the snapshot was taken (scenario setup or a graded
            # CREATE INDEX) keep the deterministic values CREATE INDEX computed for them.
            relations = relations + preserved

    restored_relations = 0
    for rel in relations:
        cur.execute(
            """
            SELECT pg_catalog.pg_restore_relation_stats(
                'schemaname', %s::text,
                'relname', %s::text,
                'version', %s::integer,
                'relpages', %s::integer,
                'reltuples', %s::real,
                'relallvisible', %s::integer,
                'relallfrozen', %s::integer
            ) AS ok
            """,
            (
                str(rel["schemaname"]),
                str(rel["relname"]),
                source_version,
                int(rel["relpages"]),
                float(rel["reltuples"]),
                int(rel.get("relallvisible", 0)),
                int(rel.get("relallfrozen", 0)),
            ),
        )
        res = cur.fetchone()
        ok = bool(res["ok"] if isinstance(res, dict) else res[0])
        if not ok:
            raise RuntimeError(
                f"pg_restore_relation_stats returned false for {rel['schemaname']}.{rel['relname']}"
            )
        restored_relations += 1

    restored_attributes = 0
    for attr in attributes:
        kv_sql_parts = [
            "'schemaname', %s::text",
            "'relname', %s::text",
            "'attname', %s::text",
            "'inherited', %s::boolean",
            "'version', %s::integer",
            "'null_frac', %s::real",
            "'avg_width', %s::integer",
            "'n_distinct', %s::real",
        ]
        params: list[Any] = [
            str(attr["schemaname"]),
            str(attr["relname"]),
            str(attr["attname"]),
            bool(attr.get("inherited", False)),
            source_version,
            float(attr["null_frac"]),
            int(attr["avg_width"]),
            float(attr["n_distinct"]),
        ]

        for text_key in ("most_common_vals", "histogram_bounds", "most_common_elems"):
            if attr.get(text_key) is not None:
                kv_sql_parts.append(f"'{text_key}', %s::text")
                params.append(str(attr[text_key]))

        for real_arr_key in (
            "most_common_freqs",
            "most_common_elem_freqs",
            "elem_count_histogram",
        ):
            if attr.get(real_arr_key) is not None:
                kv_sql_parts.append(f"'{real_arr_key}', %s::real[]")
                params.append([float(v) for v in attr[real_arr_key]])

        if attr.get("correlation") is not None:
            kv_sql_parts.append("'correlation', %s::real")
            params.append(float(attr["correlation"]))

        stmt = f"SELECT pg_catalog.pg_restore_attribute_stats({', '.join(kv_sql_parts)}) AS ok"
        cur.execute(stmt, tuple(params))
        res = cur.fetchone()
        ok = bool(res["ok"] if isinstance(res, dict) else res[0])
        if not ok:
            raise RuntimeError(
                f"pg_restore_attribute_stats returned false for "
                f"{attr['schemaname']}.{attr['relname']}.{attr['attname']}"
            )
        restored_attributes += 1

    return {
        "restored_relations": restored_relations,
        "restored_attributes": restored_attributes,
        "skipped_missing_relations": skipped_relations,
    }


def restore_stats_snapshot(
    dsn: str,
    snapshot: dict[str, Any],
    *,
    clear_existing: bool = True,
    skip_missing_relations: bool = False,
) -> dict[str, int]:
    """Restore relation and attribute statistics into `dsn` without running ANALYZE."""
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        return _restore_on_cursor(
            cur,
            snapshot,
            clear_existing=clear_existing,
            skip_missing_relations=skip_missing_relations,
        )


def restore_stats_file(
    dsn: str,
    path: str | Path,
    *,
    clear_existing: bool = True,
    skip_missing_relations: bool = False,
) -> dict[str, int]:
    """Load a JSON statistics file and apply it via `pg_restore_*_stats`."""
    snapshot = load_stats_snapshot(path)
    return restore_stats_snapshot(
        dsn,
        snapshot,
        clear_existing=clear_existing,
        skip_missing_relations=skip_missing_relations,
    )
