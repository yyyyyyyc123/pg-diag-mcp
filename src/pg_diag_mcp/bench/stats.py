"""Statistics for the M3 benchmark report (DESIGN.md 5.3, docs/PREREGISTRATION.md).

Data model: for one configuration (model, profile) a mapping scenario_id -> list of per-run
outcomes (1.0 pass / 0.0 otherwise; K runs per scenario). Everything here is pure Python with a
seeded `random.Random`, so results are reproducible bit for bit and need no numeric libraries.

- `pass_at_1`: mean over scenarios of the per-scenario mean over runs (scenarios weigh equally).
- `bootstrap_ci` / `paired_bootstrap_ci`: two-stage cluster bootstrap. Stage 1 resamples
  scenarios with replacement; stage 2 resamples each drawn scenario's runs with replacement.
  For a paired comparison the *same* scenario draw is used for both configurations (the runs of
  each configuration are resampled independently, since run r of A and run r of B are not
  paired). Percentile interval.
- `sign_flip_test`: exact two-sided permutation test on per-scenario differences of means
  (all 2^n sign assignments; n = 10 gives 1024).
- `holm`: Holm-Bonferroni step-down adjusted p-values.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

Outcomes = Mapping[str, Sequence[float]]

DEFAULT_RESAMPLES = 10_000
DEFAULT_SEED = 20261207


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def scenario_means(outcomes: Outcomes) -> dict[str, float]:
    return {sid: _mean(list(runs)) for sid, runs in outcomes.items() if runs}


def pass_at_1(outcomes: Outcomes) -> float:
    means = scenario_means(outcomes)
    return _mean(list(means.values()))


def _percentile(sorted_xs: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 1]) of an already sorted sequence."""
    if not sorted_xs:
        return float("nan")
    pos = q * (len(sorted_xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return sorted_xs[lo]
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    level: float = 0.95

    @property
    def half_width(self) -> float:
        return (self.high - self.low) / 2


def _resample_runs(rng: random.Random, runs: Sequence[float]) -> float:
    k = len(runs)
    return sum(runs[rng.randrange(k)] for _ in range(k)) / k


def bootstrap_ci(
    outcomes: Outcomes, *, resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> Interval:
    sids = sorted(s for s, runs in outcomes.items() if runs)
    if not sids:
        raise ValueError("no outcomes")
    rng = random.Random(seed)
    n = len(sids)
    stats: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += _resample_runs(rng, outcomes[sids[rng.randrange(n)]])
        stats.append(total / n)
    stats.sort()
    a = (1 - level) / 2
    return Interval(pass_at_1(outcomes), _percentile(stats, a), _percentile(stats, 1 - a), level)


def _common_scenarios(a: Outcomes, b: Outcomes) -> list[str]:
    sa = {s for s, r in a.items() if r}
    sb = {s for s, r in b.items() if r}
    if sa != sb:
        raise ValueError(f"paired comparison needs the same scenarios: {sorted(sa ^ sb)} differ")
    return sorted(sa)


def paired_bootstrap_ci(
    a: Outcomes, b: Outcomes, *, resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED,
    level: float = 0.95,
) -> Interval:
    """CI of pass@1(a) - pass@1(b) over the same scenarios."""
    sids = _common_scenarios(a, b)
    rng = random.Random(seed)
    n = len(sids)
    stats: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            sid = sids[rng.randrange(n)]
            total += _resample_runs(rng, a[sid]) - _resample_runs(rng, b[sid])
        stats.append(total / n)
    stats.sort()
    q = (1 - level) / 2
    est = pass_at_1({s: a[s] for s in sids}) - pass_at_1({s: b[s] for s in sids})
    return Interval(est, _percentile(stats, q), _percentile(stats, 1 - q), level)


def sign_flip_test(diffs: Sequence[float]) -> float:
    """Exact two-sided p-value of H0 "per-scenario differences are symmetric around 0".

    Enumerates all 2^n sign assignments (n <= 20). Ties with the observed |mean| count as
    at least as extreme (a tolerance absorbs floating-point noise)."""
    n = len(diffs)
    if n == 0:
        return 1.0
    if n > 20:
        raise ValueError("exact enumeration is limited to 20 scenarios")
    obs = abs(sum(diffs))
    tol = 1e-9 * max(1.0, obs)
    extreme = 0
    for signs in itertools.product((1.0, -1.0), repeat=n):
        if abs(sum(s * d for s, d in zip(signs, diffs, strict=True))) >= obs - tol:
            extreme += 1
    return extreme / 2**n


def paired_sign_flip(a: Outcomes, b: Outcomes) -> float:
    sids = _common_scenarios(a, b)
    ma, mb = scenario_means({s: a[s] for s in sids}), scenario_means({s: b[s] for s in sids})
    return sign_flip_test([ma[s] - mb[s] for s in sids])


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out


@dataclass(frozen=True)
class Comparison:
    name: str
    a: str
    b: str
    diff: Interval
    p_value: float
    p_holm: float | None = None


def compare(
    name: str, a_label: str, a: Outcomes, b_label: str, b: Outcomes, *,
    resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED, level: float = 0.95,
) -> Comparison:
    return Comparison(
        name=name, a=a_label, b=b_label,
        diff=paired_bootstrap_ci(a, b, resamples=resamples, seed=seed, level=level),
        p_value=paired_sign_flip(a, b),
    )


def with_holm(comparisons: Sequence[Comparison]) -> list[Comparison]:
    adj = holm({c.name: c.p_value for c in comparisons})
    return [Comparison(c.name, c.a, c.b, c.diff, c.p_value, adj[c.name]) for c in comparisons]


def simulate_half_width(
    pa: Sequence[float], pb: Sequence[float], *, k: int = 3, sims: int = 200,
    resamples: int = 2000, seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Monte-Carlo planning aid: median and 90th percentile of the paired-bootstrap 95% CI
    half-width when scenario i passes with probability pa[i] / pb[i] in each of k runs."""
    if len(pa) != len(pb):
        raise ValueError("pa and pb need one probability per scenario")
    rng = random.Random(seed)
    widths: list[float] = []
    for s in range(sims):
        a = {f"s{i}": [float(rng.random() < p) for _ in range(k)] for i, p in enumerate(pa)}
        b = {f"s{i}": [float(rng.random() < p) for _ in range(k)] for i, p in enumerate(pb)}
        widths.append(paired_bootstrap_ci(a, b, resamples=resamples, seed=seed + s).half_width)
    widths.sort()
    return _percentile(widths, 0.5), _percentile(widths, 0.9)
