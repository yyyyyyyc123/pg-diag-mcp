#!/usr/bin/env python3
"""Exploratory, not pre-registered: what would the fixes rejected by fix type have achieved?

In M3 the grader rejected some submissions before executing them because their `fix_type` was
not in the scenario's `allowed_fix_types` (the system prompt does not list those per scenario).
This script re-grades exactly those submissions with every fix type allowed, through the same
`grade_submission` path (fresh clone in the fault state, same metric and threshold), and writes
the outcome next to the results. It never changes `trials.jsonl` or the pre-registered report.

Needs the benchmark database and the extracted trajectories:

    (cd results/m3-blind && tar -xJf trials-and-runlog.tar.xz)
    .venv/bin/python scripts/regrade_any_fix_type.py results/m3-blind
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scenario_ctl import _runner  # noqa: E402

from pg_diag_mcp.bench.grader import grade_submission  # noqa: E402
from pg_diag_mcp.bench.scenarios import DEFAULT_SCENARIO_ROOT, discover_scenarios  # noqa: E402

REJECTED = "is not accepted for this root cause"
ALL_FIX_TYPES = ("index", "rewrite", "maintenance", "config")


def final_records(trials_jsonl: Path) -> list[dict]:
    final: dict[str, dict] = {}
    for line in trials_jsonl.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("status") != "harness_error":
            final[rec["trial_id"]] = rec
    return [final[k] for k in sorted(final)]


def submitted_args(log: Path) -> dict:
    for line in log.read_text(encoding="utf-8").splitlines():
        ev = json.loads(line)
        if ev.get("type") == "submit":
            return ev["args"]
    raise SystemExit(f"no submit event in {log}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    scenarios = {s.id: s for s in discover_scenarios(DEFAULT_SCENARIO_ROOT, split="blind")}
    runner = _runner()
    rows = []
    for rec in final_records(args.results / "trials.jsonl"):
        if REJECTED not in (rec.get("reason") or ""):
            continue
        log = args.results / "trials" / f"{rec['trial_id']}__a{rec['attempt']}.jsonl"
        sub = submitted_args(log)
        sc = scenarios[rec["scenario_id"]]
        relaxed = dataclasses.replace(
            sc, grading=dataclasses.replace(sc.grading, allowed_fix_types=ALL_FIX_TYPES))
        res = grade_submission(runner, relaxed, sub)
        rows.append({
            "trial_id": rec["trial_id"], "scenario_id": sc.id, "model": rec["model_name"],
            "profile": rec["profile"], "fix_type": sub.get("fix_type"),
            "allowed_fix_types": list(sc.grading.allowed_fix_types),
            "root_cause_submitted": sub.get("root_cause"), "status_any_fix_type": res.status,
            "reduction_pct": res.reduction_pct, "threshold_pct": sc.grading.min_reduction_pct,
            "reason": res.reason,
        })
        print(f"{rec['trial_id']}: {res.status} {res.reduction_pct}", flush=True)

    summary = Counter((r["scenario_id"], r["status_any_fix_type"]) for r in rows)
    out = args.out or args.results / "sensitivity-any-fix-type.json"
    out.write_text(json.dumps({
        "note": "Exploratory, not pre-registered. Submissions rejected by fix type in M3, "
                "re-graded with every fix type allowed; trials.jsonl and the report are unchanged.",
        "summary": [{"scenario_id": s, "status": st, "n": n} for (s, st), n in sorted(summary.items())],
        "trials": rows,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(rows)} re-graded -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
