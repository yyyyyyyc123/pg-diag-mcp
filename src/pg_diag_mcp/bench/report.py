"""M3 report: per-configuration metrics and pre-registered hypothesis tests from a matrix run.

Scoring (docs/PREREGISTRATION.md): a trial scores 1 if the grader status is `pass`, 0 for
`fail`, `invalid_submission` and `unsubmitted`. `ungradable`, `harness_error` (after retries)
and `cost_limit` trials are excluded from pass@1 and listed separately; a scenario keeps the
runs that remain.

Hypotheses come from a TOML file:

    [[comparison]]
    name = "H1-chat"            # unique
    family = "H1"               # Holm correction is applied within a family
    a = "deepseek-chat:A"       # model:profile
    b = "deepseek-chat:E"
    margin = -0.25              # optional non-inferiority margin (pass@1 points)
    level = 0.9833              # optional CI level (default 0.95), e.g. Bonferroni for a family
    sequence = 1                # optional: fixed-sequence (hierarchical) testing within the
                                # family -- a claim is confirmatory only if it and every earlier
                                # step of the sequence hold (non-inferior, or CI above 0)
"""

from __future__ import annotations

import json
import statistics
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pg_diag_mcp.bench import stats
from pg_diag_mcp.bench.matrix import final_records, read_records

SCORED = {"pass": 1.0, "fail": 0.0, "invalid_submission": 0.0, "unsubmitted": 0.0}
EXCLUDED = {"ungradable", "harness_error", "cost_limit"}
RECOVERY_WINDOW = 2  # tool events after an error in which a success of the same tool counts


def config_key(rec: Mapping[str, Any]) -> str:
    return f"{rec.get('model_name') or rec.get('model')}:{rec['profile']}"


def outcomes_by_config(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        if rec["status"] in SCORED:
            out[config_key(rec)][rec["scenario_id"]].append(SCORED[rec["status"]])
    return {k: dict(v) for k, v in out.items()}


def error_recovery(events: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """(errors, recovered): a tool error is recovered when one of the next RECOVERY_WINDOW tool
    events calls the same tool without error."""
    tools = [e for e in events if e.get("type") == "tool"]
    errors = recovered = 0
    for i, ev in enumerate(tools):
        if not ev.get("is_error"):
            continue
        errors += 1
        if any(n.get("name") == ev.get("name") and not n.get("is_error")
               for n in tools[i + 1:i + 1 + RECOVERY_WINDOW]):
            recovered += 1
    return errors, recovered


def _log_events(trials_dir: Path, rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    path = trials_dir / f"{rec['trial_id']}__a{rec.get('attempt', 1)}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@dataclass
class ConfigRow:
    config: str
    n: int
    excluded: int
    pass_at_1: stats.Interval
    root_cause_acc: float
    unsubmitted_rate: float
    invalid_call_rate: float
    recovery_rate: float | None
    median_steps: float
    median_reduction_pass: float | None
    index_passes: int  # passing trials whose fix was an index
    median_added_index_mb: float | None  # over those trials
    tokens_in: int
    tokens_cache_hit: int
    tokens_out: int
    tokens_reasoning: int
    usd: float
    usd_actual: float
    usd_per_pass: float | None


def config_rows(
    run_dir: Path, *, resamples: int = stats.DEFAULT_RESAMPLES, seed: int = stats.DEFAULT_SEED,
) -> tuple[list[ConfigRow], list[dict[str, Any]], list[dict[str, Any]]]:
    all_records = read_records(run_dir / "trials.jsonl")
    final = list(final_records(all_records).values())
    outcomes = outcomes_by_config(final)
    by_cfg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in final:
        by_cfg[config_key(rec)].append(rec)
    rows = []
    for cfg in sorted(by_cfg):
        recs = by_cfg[cfg]
        scored = [r for r in recs if r["status"] in SCORED]
        n = len(scored)
        errs = recov = 0
        for r in scored:
            e, rv = error_recovery(_log_events(run_dir / "trials", r))
            errs, recov = errs + e, recov + rv
        calls = sum(r["tool_calls"] for r in scored)
        passes = [r for r in scored if r["status"] == "pass"]
        usd = sum(r["cost_usd"] for r in recs)
        rows.append(ConfigRow(
            config=cfg, n=n, excluded=len(recs) - n,
            pass_at_1=(stats.bootstrap_ci(outcomes[cfg], resamples=resamples, seed=seed)
                       if cfg in outcomes else stats.Interval(float("nan"), float("nan"), float("nan"))),
            root_cause_acc=sum(bool(r["root_cause_correct"]) for r in scored) / n if n else float("nan"),
            unsubmitted_rate=sum(r["status"] == "unsubmitted" for r in scored) / n if n else float("nan"),
            invalid_call_rate=sum(r["invalid_tool_calls"] for r in scored) / calls if calls else 0.0,
            recovery_rate=recov / errs if errs else None,
            median_steps=statistics.median(r["steps"] for r in scored) if scored else float("nan"),
            median_reduction_pass=(statistics.median(r["reduction_pct"] for r in passes
                                                     if r["reduction_pct"] is not None)
                                   if any(r["reduction_pct"] is not None for r in passes) else None),
            index_passes=len(idx := [r["added_index_bytes"] for r in passes
                                     if r.get("fix_type") == "index"
                                     and r.get("added_index_bytes") is not None]),
            median_added_index_mb=statistics.median(idx) / 2**20 if idx else None,
            tokens_in=sum(r["prompt_tokens"] for r in recs),
            tokens_cache_hit=sum(r.get("cache_hit_tokens", 0) for r in recs),
            tokens_out=sum(r["completion_tokens"] for r in recs),
            tokens_reasoning=sum(r.get("reasoning_tokens", 0) for r in recs),
            usd=usd, usd_actual=sum(r.get("cost_usd_actual", 0.0) for r in recs),
            usd_per_pass=usd / len(passes) if passes else None,
        ))
    excluded = [r for r in final if r["status"] in EXCLUDED]
    retries = [r for r in all_records if r not in final]
    return rows, excluded, retries


def hypothesis_results(
    run_dir: Path, hypotheses_path: Path, *, resamples: int = stats.DEFAULT_RESAMPLES,
    seed: int = stats.DEFAULT_SEED,
) -> list[dict[str, Any]]:
    spec = tomllib.loads(hypotheses_path.read_text(encoding="utf-8"))
    final = list(final_records(read_records(run_dir / "trials.jsonl")).values())
    outcomes = outcomes_by_config(final)
    families: dict[str, list[tuple[stats.Comparison, float | None, int | None]]] = defaultdict(list)
    for c in spec.get("comparison", []):
        if c["a"] not in outcomes or c["b"] not in outcomes:
            continue
        a, b = outcomes[c["a"]], outcomes[c["b"]]
        common = sorted(set(a) & set(b))
        cmp_ = stats.compare(c["name"], c["a"], {s: a[s] for s in common}, c["b"],
                             {s: b[s] for s in common}, resamples=resamples, seed=seed,
                             level=float(c.get("level", 0.95)))
        families[c.get("family", c["name"])].append((cmp_, c.get("margin"), c.get("sequence")))
    out = []
    for fam, items in families.items():
        adjusted = stats.with_holm([c for c, _, _ in items])
        fam_rows = []
        for c, (_, margin, seq) in zip(adjusted, items, strict=True):
            row = {"family": fam, "name": c.name, "a": c.a, "b": c.b, "level": c.diff.level,
                   "diff": c.diff.estimate, "ci_low": c.diff.low, "ci_high": c.diff.high,
                   "p": c.p_value, "p_holm": c.p_holm}
            if margin is not None:
                row["margin"] = margin
                row["non_inferior"] = c.diff.low > margin
            if seq is not None:
                row["sequence"] = int(seq)
            fam_rows.append(row)
        seq_rows = sorted((r for r in fam_rows if "sequence" in r), key=lambda r: r["sequence"])
        gate_open = True
        for r in seq_rows:
            holds = r["non_inferior"] if "margin" in r else r["ci_low"] > 0
            r["confirmed"] = gate_open and holds
            gate_open = r["confirmed"]
        out.extend(fam_rows)
    return out


def _seq(h: Mapping[str, Any]) -> str:
    return f"{h['sequence']}: {h['confirmed']}" if "sequence" in h else "—"


def _pct(x: float | None) -> str:
    return "—" if x is None or x != x else f"{100 * x:.1f}%"


def render_markdown(rows: Sequence[ConfigRow], hyps: Sequence[Mapping[str, Any]],
                    excluded: Sequence[Mapping[str, Any]], retries: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "| config | n | pass@1 [95% CI] | root cause | unsubmitted | invalid calls | error recovery | "
        "median steps | median reduction (pass) | median added index MB (index passes) | "
        "tokens in (cache hit) / out (reasoning) | USD (std) | USD actual | USD / pass |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ci = r.pass_at_1
        lines.append(
            f"| {r.config} | {r.n}{f' (+{r.excluded} excl.)' if r.excluded else ''} | "
            f"{_pct(ci.estimate)} [{_pct(ci.low)}, {_pct(ci.high)}] | {_pct(r.root_cause_acc)} | "
            f"{_pct(r.unsubmitted_rate)} | {_pct(r.invalid_call_rate)} | {_pct(r.recovery_rate)} | "
            f"{r.median_steps:g} | {'—' if r.median_reduction_pass is None else f'{r.median_reduction_pass:.1f}%'} | "
            f"{'—' if r.median_added_index_mb is None else f'{r.median_added_index_mb:.1f} (n={r.index_passes})'} | "
            f"{r.tokens_in:,} ({r.tokens_cache_hit:,}) / {r.tokens_out:,} ({r.tokens_reasoning:,}) | "
            f"{r.usd:.4f} | {r.usd_actual:.4f} | {'—' if r.usd_per_pass is None else f'{r.usd_per_pass:.4f}'} |"
        )
    if hyps:
        lines += ["", "| family | comparison | a − b pass@1 [CI] | p (sign-flip) | p (Holm) | margin | non-inferior | sequence: confirmed |",
                  "|---|---|---|---|---|---|---|---|"]
        for h in hyps:
            lines.append(
                f"| {h['family']} | {h['name']}: {h['a']} vs {h['b']} | {_pct(h['diff'])} "
                f"{h['level']:.2%} "
                f"[{_pct(h['ci_low'])}, {_pct(h['ci_high'])}] | {h['p']:.4f} | {h['p_holm']:.4f} | "
                f"{_pct(h.get('margin'))} | {h.get('non_inferior', '—')} | "
                f"{_seq(h)} |"
            )
    if excluded:
        lines += ["", "Excluded trials: " + ", ".join(f"{r['trial_id']} ({r['status']})" for r in excluded)]
    if retries:
        lines += ["", f"Re-run attempts (harness or provider error, no grade): {len(retries)}"]
    return "\n".join(lines) + "\n"
