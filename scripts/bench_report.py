"""Report for a run_matrix.py output directory.

Usage:
  python scripts/bench_report.py results/<run> [--hypotheses docs/prereg_hypotheses.toml]
                                 [--resamples 10000] [--seed 20261207]

Writes <run>/report.md and <run>/report.json and prints the Markdown.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from pg_diag_mcp.bench import stats
from pg_diag_mcp.bench.report import config_rows, hypothesis_results, render_markdown


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--hypotheses", default="")
    ap.add_argument("--resamples", type=int, default=stats.DEFAULT_RESAMPLES)
    ap.add_argument("--seed", type=int, default=stats.DEFAULT_SEED)
    args = ap.parse_args(argv)
    run = Path(args.run_dir)
    rows, excluded, retries = config_rows(run, resamples=args.resamples, seed=args.seed)
    hyps = (hypothesis_results(run, Path(args.hypotheses), resamples=args.resamples, seed=args.seed)
            if args.hypotheses else [])
    md = render_markdown(rows, hyps, excluded, retries)
    (run / "report.md").write_text(md, encoding="utf-8")
    (run / "report.json").write_text(json.dumps({
        "configs": [asdict(r) for r in rows], "hypotheses": hyps,
        "excluded": [r["trial_id"] for r in excluded], "retried_attempts": len(retries),
        "resamples": args.resamples, "seed": args.seed,
    }, indent=2, default=str), encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
