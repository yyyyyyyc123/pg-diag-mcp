"""Run the M3 benchmark matrix: models x profiles x scenarios x K, sequentially and resumably.

Usage:
  python scripts/run_matrix.py --models deepseek-flash-nothink deepseek-flash-think \\
      --profiles A --split dev --scenarios dev_001 --k 1 --max-cost-usd 1 --out results/smoke-<date>
  python scripts/run_matrix.py --models deepseek-flash-nothink deepseek-flash-think \\
      deepseek-v4-pro-think --model-profiles deepseek-v4-pro-think=A,E --split blind --k 3 \\
      --max-cost-usd 25 --prereg-tag prereg-v1 --out results/m3-blind
  python scripts/run_matrix.py ... --plan-only            # print the shuffled plan and exit

Models are names from src/pg_diag_mcp/bench/model_registry.toml (LiteLLM model string, request
parameters, locked prices). API keys come from the environment or `--env-file` (KEY=VALUE lines;
values are never printed). Re-running the same command with the same --out resumes; a changed
plan (models, profiles, scenarios, K, seed) is refused. The blind split needs --prereg-tag and a
clean checkout at that tag. See src/pg_diag_mcp/bench/matrix.py for the budget and retry rules.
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
    run_trial,
    system_prompt_sha256,
)
from pg_diag_mcp.bench.matrix import (  # noqa: E402
    FROZEN_TAG,
    MatrixError,
    budget_allows,
    build_plan_by_model,
    check_blind_allowed,
    frozen_code_matches,
    git_state,
    is_out_of_balance,
    load_env_file,
    next_trial,
    parse_model_profiles,
    pending,
    plan_sha256,
    read_records,
    spent_usd,
)
from pg_diag_mcp.bench.model_registry import DEFAULT_REGISTRY, load_registry  # noqa: E402
from pg_diag_mcp.bench.scenarios import discover_scenarios  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ALL_PROFILES = ["A", "B", "C", "D", "E"]


def _select_scenarios(split: str, wanted: list[str]) -> list[str]:
    ids = [s.id for s in discover_scenarios(split=split)]
    if not wanted:
        return ids
    chosen = [i for i in ids if i in wanted or "_".join(i.split("_")[:2]) in wanted]
    if not chosen:
        raise MatrixError(f"no {split} scenario matches {wanted}")
    return chosen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="registry names")
    ap.add_argument("--profiles", nargs="+", default=ALL_PROFILES, choices=ALL_PROFILES,
                    help="profiles for every model (see --model-profiles)")
    ap.add_argument("--model-profiles", nargs="*", default=[], metavar="MODEL=P,P",
                    help="per-model profile subset, e.g. deepseek-v4-pro-think=A,E")
    ap.add_argument("--split", default="dev", choices=["dev", "blind"])
    ap.add_argument("--scenarios", nargs="*", default=[])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--max-cost-usd", type=float, required=True,
                    help="hard cap on the standard-price cost of the whole matrix")
    ap.add_argument("--first-trial-estimate-usd", type=float, default=0.10,
                    help="assumed cost of a model's first trial when checking the budget")
    ap.add_argument("--max-retries", type=int, default=2,
                    help="re-runs of trials that ended in a harness/provider error (no grade)")
    ap.add_argument("--max-consecutive-errors", type=int, default=3,
                    help="halt after this many harness/provider errors in a row (0: never); "
                         "re-run the same command to resume")
    ap.add_argument("--out", default="")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--env-file", default="")
    ap.add_argument("--prereg-tag", default="")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args(argv)

    try:
        registry = load_registry(args.registry)
        unknown = [m for m in args.models if m not in registry]
        if unknown:
            raise MatrixError(f"unknown models {unknown}; registered: {sorted(registry)}")
        scenarios = _select_scenarios(args.split, args.scenarios)
        model_profiles = parse_model_profiles(args.models, args.profiles, args.model_profiles)
        bad = sorted({p for ps in model_profiles.values() for p in ps} - set(ALL_PROFILES))
        if bad:
            raise MatrixError(f"unknown profiles {bad}")
        plan = build_plan_by_model(model_profiles, scenarios, args.k, args.seed)
        if args.plan_only:
            for t in plan:
                print(t.trial_id)
            print(f"{len(plan)} trials, plan sha256 {plan_sha256(plan)}")
            return 0
        if args.split == "blind":
            check_blind_allowed(REPO, args.prereg_tag)
        elif not frozen_code_matches(REPO):
            # Dev runs are allowed on post-M3 tool code (security fixes); their results are not
            # comparable with M3. The run's git state records this as well.
            print(f"[matrix] note: tool code differs from {FROZEN_TAG}; results are not "
                  "comparable with the published M3 run", file=sys.stderr)
    except MatrixError as exc:
        print(f"[matrix] refused: {exc}", file=sys.stderr)
        return 2

    if args.env_file:
        names = load_env_file(args.env_file)
        print(f"[matrix] loaded {len(names)} variable(s) from {args.env_file}: {', '.join(names)}")

    out = Path(args.out or f"results/{time.strftime('%Y%m%d-%H%M%S')}-{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    plan_path, trials_path = out / "plan.json", out / "trials.jsonl"
    sha = plan_sha256(plan)
    plan_doc = {
        "plan_sha256": sha, "split": args.split, "models": sorted(args.models),
        "profiles": {m: sorted(p) for m, p in sorted(model_profiles.items())}, "scenarios": scenarios, "k": args.k, "seed": args.seed,
        "max_steps": args.max_steps, "max_cost_usd": args.max_cost_usd,
        "system_prompt_sha256": system_prompt_sha256(),
        "model_specs": {m: registry[m].describe() for m in sorted(args.models)},
        "prereg_tag": args.prereg_tag or None,
        "trials": [asdict(t) for t in plan],
    }
    if plan_path.exists():
        old = json.loads(plan_path.read_text(encoding="utf-8"))
        if old.get("plan_sha256") != sha or old.get("model_specs") != plan_doc["model_specs"]:
            print("[matrix] refused: --out holds a different plan or model registry", file=sys.stderr)
            return 2
        if old.get("max_cost_usd") != args.max_cost_usd:
            print(f"[matrix] note: max cost changed {old.get('max_cost_usd')} -> {args.max_cost_usd}")
    else:
        plan_doc["git_at_start"] = git_state(REPO)
        plan_path.write_text(json.dumps(plan_doc, indent=2), encoding="utf-8")

    runner = _runner()
    by_id = {s.id: s for s in discover_scenarios(split=args.split)}
    (out / "trials").mkdir(exist_ok=True)
    halted = ""
    streak = 0  # harness errors in a row in this session (a resumed run starts at 0)
    while True:
        records = read_records(trials_path)
        t = next_trial(plan, records, args.max_retries)
        if t is None:
            break
        ok, remaining = budget_allows(records, t.model, args.max_cost_usd, args.first_trial_estimate_usd)
        if not ok:
            halted = f"budget: ${remaining:.4f} left of ${args.max_cost_usd}"
            break
        attempt = 1 + sum(r["trial_id"] == t.trial_id for r in records)
        rec = run_trial(
            runner, by_id[t.scenario], model=registry[t.model].litellm_model, profile=t.profile,
            out_dir=out / "trials", max_steps=args.max_steps, spec=registry[t.model], rep=t.rep,
            trial_id=t.trial_id, log_name=f"{t.trial_id}__a{attempt}.jsonl", clone_prefix="m3",
            cost_limit_usd=remaining,
            meta_extra={"plan_sha256": sha, "attempt": attempt, "split": args.split},
        )
        row = asdict(rec) | {"attempt": attempt, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with trials_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        done = len(plan) - len(pending(plan, read_records(trials_path), args.max_retries))
        print(f"[matrix] {done}/{len(plan)} {t.trial_id}: {rec.status} rc={rec.root_cause_submitted} "
              f"fix={rec.fix_type} steps={rec.steps} usd={rec.cost_usd:.4f} "
              f"total=${spent_usd(read_records(trials_path)):.4f} {rec.reason[:100]}", flush=True)
        if rec.status == "cost_limit":
            halted = "a trial reached the cost limit"
            break
        if is_out_of_balance(row):
            halted = "the provider reports an insufficient balance; top up and re-run to resume"
            break
        streak = streak + 1 if rec.status == "harness_error" else 0
        if args.max_consecutive_errors and streak >= args.max_consecutive_errors:
            halted = (f"{streak} harness/provider errors in a row (last: {rec.reason[:160]}); "
                      "re-run the same command to resume")
            break

    records = read_records(trials_path)
    left = len(pending(plan, records, args.max_retries))
    print(f"[matrix] {len(plan) - left}/{len(plan)} trials done, ${spent_usd(records):.4f} spent"
          + (f"; halted ({halted})" if halted else ""))
    return 3 if halted else 0


if __name__ == "__main__":
    raise SystemExit(main())
