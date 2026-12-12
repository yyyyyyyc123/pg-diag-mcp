"""Dry run of a real model on the dev set (DESIGN.md 4.1: before the final m1-freeze).

Usage:
  python scripts/dry_run.py --model deepseek/deepseek-chat --profiles A E [--scenarios ID ...]
                            [--max-steps 25] [--out logs/dryrun/<run>]

Needs the `bench` extra (LiteLLM) and the provider's API key in the environment
(e.g. DEEPSEEK_API_KEY) or in `--env-file .env` (KEY=VALUE lines; values are never printed, and
variables already set in the environment win). Trials run one at a time (the grader times queries). Each trial writes
`<out>/<scenario>__<profile>.jsonl`; `<out>/summary.jsonl` gets one line per trial as it finishes
and `<out>/summary.md` the table at the end.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scenario_ctl import _runner  # noqa: E402

from pg_diag_mcp.bench.agent_runner import (  # noqa: E402
    DEFAULT_MAX_STEPS,
    TrialRecord,
    run_trial,
    system_prompt_sha256,
)
from pg_diag_mcp.bench.matrix import load_env_file  # noqa: E402
from pg_diag_mcp.bench.scenarios import discover_scenarios  # noqa: E402


def _table(records: list[TrialRecord]) -> str:
    lines = [
        "| scenario | profile | status | root cause | fix_type | reduction | steps | tool calls (invalid) | tokens in/out | USD | wall s |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        rc = "—" if r.root_cause_correct is None else ("✓" if r.root_cause_correct else f"✗ {r.root_cause_submitted}")
        red = "—" if r.reduction_pct is None else f"{r.reduction_pct:.1f}%"
        lines.append(
            f"| {r.scenario_id} | {r.profile} | {r.status} | {rc} | {r.fix_type or '—'} | {red} | "
            f"{r.steps} | {r.tool_calls} ({r.invalid_tool_calls}) | {r.prompt_tokens}/{r.completion_tokens} | "
            f"{r.cost_usd:.4f} | {r.wall_s} |"
        )
    by_profile: dict[str, list[TrialRecord]] = {}
    for r in records:
        by_profile.setdefault(r.profile, []).append(r)
    lines += ["", "| profile | pass | root cause correct | unsubmitted | USD |", "|---|---|---|---|---|"]
    for prof, rs in sorted(by_profile.items()):
        n = len(rs)
        lines.append(
            f"| {prof} | {sum(r.status == 'pass' for r in rs)}/{n} | "
            f"{sum(bool(r.root_cause_correct) for r in rs)}/{n} | "
            f"{sum(r.status == 'unsubmitted' for r in rs)}/{n} | {sum(r.cost_usd for r in rs):.4f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--profiles", nargs="+", default=["A", "E"])
    ap.add_argument("--scenarios", nargs="*", default=[])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--out", default="")
    ap.add_argument("--env-file", default="",
                    help="KEY=VALUE file with API keys and PG_* DSNs, e.g. .env (see .env.example)")
    args = ap.parse_args(argv)
    if args.env_file:
        # Before _runner(): it reads PG_BENCH_ADMIN_DSN / PG_DIAG_DSN / PG_BENCH_APP_DSN.
        names = load_env_file(args.env_file)
        print(f"[dry-run] loaded {len(names)} variable(s) from {args.env_file}: {', '.join(names)}")

    scenarios = [s for s in discover_scenarios() if s.split == args.split]
    if args.scenarios:
        wanted = set(args.scenarios)
        scenarios = [s for s in scenarios if s.id in wanted or s.id.split("_")[0] + "_" + s.id.split("_")[1] in wanted]
        if not scenarios:
            ap.error(f"no scenario matches {sorted(wanted)}")
    run_name = time.strftime("%Y%m%d-%H%M%S") + "-" + args.model.replace("/", "_")
    out = Path(args.out or f"logs/dryrun/{run_name}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({
        "model": args.model, "profiles": args.profiles, "scenarios": [s.id for s in scenarios],
        "max_steps": args.max_steps, "system_prompt_sha256": system_prompt_sha256(),
    }, indent=2), encoding="utf-8")

    runner = _runner()
    records: list[TrialRecord] = []
    for scenario in scenarios:
        for profile in args.profiles:
            rec = run_trial(runner, scenario, model=args.model, profile=profile, out_dir=out,
                            max_steps=args.max_steps)
            records.append(rec)
            with (out / "summary.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            print(f"[dry-run] {scenario.id} {profile}: {rec.status} rc={rec.root_cause_submitted} "
                  f"fix={rec.fix_type} red={rec.reduction_pct} steps={rec.steps} "
                  f"usd={rec.cost_usd:.4f} {rec.reason[:120]}", flush=True)
    table = _table(records)
    (out / "summary.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"[dry-run] logs in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
