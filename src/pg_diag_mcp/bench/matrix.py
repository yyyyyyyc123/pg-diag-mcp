"""Benchmark matrix: plan, guard, resume and budget logic behind `scripts/run_matrix.py`.

A matrix is models x profiles x scenarios x K repetitions, where each model may run its own
subset of profiles (e.g. a flagship model only on A and E). The whole plan is shuffled with a fixed
seed (so model, profile and scenario are not confounded with time of day or API drift), written
to `<out>/plan.json` together with a SHA-256 of the ordered trial list, and executed strictly
sequentially (DESIGN.md 2.3: trials sharing one PostgreSQL instance must not overlap).
Finished trials are appended to `<out>/trials.jsonl`; re-running the same command resumes.

Budget: `max_cost_usd` is a hard cap on the standard-price cost of the whole matrix. A trial is
only started when the remaining budget covers the most expensive trial seen so far for that
model, and each trial gets the remaining budget as its own limit (the agent loop stops before a
request that would cross it). A trial stopped that way is recorded as `cost_limit` and the
matrix halts.

Retries: a trial that ended without a grade because the harness or the provider failed
(`harness_error`: connection or API error after LiteLLM's own retries, a crashed MCP process) is
re-run from scratch on a fresh clone, at most `max_retries` times. The failed attempt produced no
grade, so re-running it cannot select outcomes. Every graded or unsubmitted trial is final. An
error that says the account is out of balance (HTTP 402) halts the matrix instead of burning
retries. All attempts stay in trials.jsonl and the report discloses them.

Outages (added after the M3 blind run, see results/m3-blind/DEVIATIONS.md): a failed trial is
retried only after every trial that has not been attempted yet (`next_trial`), and
`run_matrix.py --max-consecutive-errors N` halts the matrix after N `harness_error` records in a
row, so a provider outage pauses the run instead of exhausting the retries of many trials. The
`prereg-v1` blind run retried a failed trial immediately and had no such stop.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

FROZEN_TAG = "m1-freeze"
# Tool code, descriptions and error texts (everything outside bench/) must equal m1-freeze.
FROZEN_PATHSPEC = ["src/pg_diag_mcp", ":(exclude)src/pg_diag_mcp/bench"]
# Must equal the pre-registration tag for a blind run (harness, grader, scenarios, registry).
PREREG_PATHSPEC = ["src", "scenarios", "data", "scripts", "pyproject.toml", "uv.lock"]


class MatrixError(RuntimeError):
    pass


@dataclass(frozen=True)
class PlannedTrial:
    trial_id: str
    model: str
    profile: str
    scenario: str
    rep: int


def trial_id(model: str, profile: str, scenario: str, rep: int) -> str:
    return f"{model}__{profile}__{scenario}__r{rep}"


def build_plan(
    models: Sequence[str], profiles: Sequence[str], scenarios: Sequence[str], k: int, seed: int,
) -> list[PlannedTrial]:
    """Every model on the same profiles."""
    if len(set(models)) != len(models):
        raise MatrixError(f"duplicate models: {list(models)}")
    return build_plan_by_model({m: profiles for m in models}, scenarios, k, seed)


def build_plan_by_model(
    model_profiles: Mapping[str, Sequence[str]], scenarios: Sequence[str], k: int, seed: int,
) -> list[PlannedTrial]:
    """Each model with its own profiles; one plan, shuffled once with `seed`."""
    if k < 1:
        raise MatrixError("k must be >= 1")
    if not model_profiles:
        raise MatrixError("no models")
    checks = [("scenarios", scenarios)] + [(f"profiles of {m}", p) for m, p in model_profiles.items()]
    for name, xs in checks:
        if not xs:
            raise MatrixError(f"no {name}")
        if len(set(xs)) != len(xs):
            raise MatrixError(f"duplicate {name}: {list(xs)}")
    trials = [
        PlannedTrial(trial_id(m, p, s, r), m, p, s, r)
        for m in sorted(model_profiles) for p in sorted(model_profiles[m])
        for s in sorted(scenarios) for r in range(1, k + 1)
    ]
    random.Random(seed).shuffle(trials)
    return trials


def parse_model_profiles(
    models: Sequence[str], default_profiles: Sequence[str], overrides: Sequence[str],
) -> dict[str, list[str]]:
    """`--models m1 m2 --profiles A B C D E --model-profiles m2=A,E` -> {m1: [A..E], m2: [A, E]}."""
    out = {m: list(default_profiles) for m in models}
    for item in overrides:
        name, _, profs = item.partition("=")
        name = name.strip()
        if name not in out:
            raise MatrixError(f"--model-profiles names {name!r}, which is not in --models")
        chosen = [p.strip() for p in profs.split(",") if p.strip()]
        if not chosen:
            raise MatrixError(f"--model-profiles {item!r} lists no profile")
        out[name] = chosen
    return out


def plan_sha256(plan: Sequence[PlannedTrial]) -> str:
    return hashlib.sha256(
        json.dumps([asdict(t) for t in plan], separators=(",", ":")).encode()
    ).hexdigest()


def _env_value(raw: str) -> str:
    """Value of a KEY=VALUE line, as dotenv tools read it. A value in matching quotes is taken
    verbatim between them (a trailing ` # comment` after the closing quote is dropped); an
    unquoted value ends at ` #` (a `#` after whitespace). Quotes that do not pair up are kept:
    `p@ss"word'` stays `p@ss"word'`."""
    value = raw.strip()
    if value[:1] in {'"', "'"}:
        end = value.find(value[0], 1)
        if end != -1:
            rest = value[end + 1:].strip()
            if not rest or rest.startswith("#"):
                return value[1:end]
        if len(value) >= 2 and value[-1] == value[0]:
            return value[1:-1]  # the quote character also occurs inside: keep everything between
        return value
    cut = re.search(r"\s#", value)
    return value[:cut.start()].rstrip() if cut else value


def load_env_file(path: str | Path) -> list[str]:
    """KEY=VALUE lines (comments, blank lines and `export ` prefixes allowed) into os.environ.
    Existing variables win. Returns the names set; values are never logged."""
    names: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, value = line.split("=", 1)
        key, value = key.strip(), _env_value(value)
        if key and key not in os.environ:
            os.environ[key] = value
            names.append(key)
    return names


# ------------------------------------------------------------------ results / resume


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def is_retryable(rec: dict[str, Any]) -> bool:
    return rec.get("status") == "harness_error"


# `agent_runner.describe_exception` writes "(HTTP 402)"; providers also say it in words.
_BALANCE_RE = re.compile(r"\bhttp 402\b|insufficient[ _]balance|payment required", re.IGNORECASE)


def is_out_of_balance(rec: dict[str, Any]) -> bool:
    return rec.get("status") == "harness_error" and bool(_BALANCE_RE.search(str(rec.get("reason") or "")))


def trailing_harness_errors(records: Sequence[dict[str, Any]]) -> int:
    """Number of consecutive `harness_error` records at the end of `records`."""
    n = 0
    for rec in reversed(records):
        if not is_retryable(rec):
            break
        n += 1
    return n


def final_records(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """trial_id -> the attempt that counts: the first non-retryable attempt, else the last."""
    out: dict[str, dict[str, Any]] = {}
    for rec in records:
        tid = rec["trial_id"]
        prev = out.get(tid)
        if prev is None or is_retryable(prev):
            out[tid] = rec
    return out


def pending(
    plan: Sequence[PlannedTrial], records: Sequence[dict[str, Any]], max_retries: int,
) -> list[PlannedTrial]:
    attempts: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        attempts.setdefault(rec["trial_id"], []).append(rec)
    todo = []
    for t in plan:
        recs = attempts.get(t.trial_id, [])
        if not recs:
            todo.append(t)
        elif all(is_retryable(r) for r in recs) and len(recs) <= max_retries:
            todo.append(t)
    return todo


def next_trial(
    plan: Sequence[PlannedTrial], records: Sequence[dict[str, Any]], max_retries: int,
) -> PlannedTrial | None:
    """The trial to run next: the first pending one in plan order with the fewest attempts so
    far, so a failed trial is retried only after every not-yet-attempted trial. A burst of
    provider errors therefore spreads over different trials instead of using up one trial's
    retries."""
    todo = pending(plan, records, max_retries)
    if not todo:
        return None
    counts: dict[str, int] = {}
    for rec in records:
        counts[rec["trial_id"]] = counts.get(rec["trial_id"], 0) + 1
    return min(todo, key=lambda t: counts.get(t.trial_id, 0))  # min is stable: plan order wins ties


def spent_usd(records: Iterable[dict[str, Any]]) -> float:
    return sum(float(r.get("cost_usd") or 0.0) for r in records)


def max_trial_cost(records: Iterable[dict[str, Any]], model: str) -> float:
    return max((float(r.get("cost_usd") or 0.0) for r in records if r.get("model_name") == model),
               default=0.0)


def budget_allows(
    records: Sequence[dict[str, Any]], model: str, max_cost_usd: float,
    first_trial_estimate: float,
) -> tuple[bool, float]:
    """(may start, remaining). The next trial is assumed to cost as much as the most expensive
    one so far for this model, or `first_trial_estimate` before the first."""
    remaining = max_cost_usd - spent_usd(records)
    need = max_trial_cost(records, model) or first_trial_estimate
    return remaining > 0 and need <= remaining, remaining


# ------------------------------------------------------------------ git guards


def _git(*args: str, cwd: Path | None = None) -> str:
    res = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise MatrixError(f"git {' '.join(args)} failed: {res.stderr.strip()}")
    return res.stdout.strip()


def git_state(repo: Path) -> dict[str, Any]:
    try:
        return {
            "commit": _git("rev-parse", "HEAD", cwd=repo),
            "describe": _git("describe", "--tags", "--always", "--dirty", cwd=repo),
            "m1_freeze": _git("rev-parse", f"{FROZEN_TAG}^{{commit}}", cwd=repo),
            "tool_code_matches_m1_freeze": frozen_code_matches(repo),
        }
    except MatrixError as exc:
        return {"error": str(exc)}


def frozen_code_matches(repo: Path) -> bool:
    """Whether the tool code outside bench/ equals m1-freeze (committed and in the working tree).

    Only files that existed at m1-freeze count: code added later beside it (the web console)
    does not change what the agent sees.
    """
    res = subprocess.run(["git", "diff", "--quiet", "--diff-filter=MDT", FROZEN_TAG, "--",
                          *FROZEN_PATHSPEC], cwd=repo, check=False)
    if res.returncode > 1:
        raise MatrixError(f"git diff against {FROZEN_TAG} failed")
    return res.returncode == 0


def check_frozen(repo: Path) -> None:
    """Refuse unless the tool code equals m1-freeze. Enforced for blind runs only: after M3 the
    tool code received security fixes (DEVIATIONS.md), and dev runs on it are allowed."""
    if not frozen_code_matches(repo):
        raise MatrixError(f"frozen tool code differs from {FROZEN_TAG}")


def check_blind_allowed(repo: Path, prereg_tag: str | None) -> None:
    """A blind-split run needs the pre-registration tag, HEAD at that tag, no uncommitted change
    to the code, scenarios or registry, and unchanged frozen tool code."""
    if not prereg_tag:
        raise MatrixError("the blind split runs only with --prereg-tag (after pre-registration)")
    tag_commit = _git("rev-parse", f"{prereg_tag}^{{commit}}", cwd=repo)
    head = _git("rev-parse", "HEAD", cwd=repo)
    if tag_commit != head:
        raise MatrixError(f"HEAD {head[:9]} is not the pre-registration tag {prereg_tag} ({tag_commit[:9]})")
    dirty = _git("status", "--porcelain", "--", *PREREG_PATHSPEC, cwd=repo)
    if dirty:
        raise MatrixError(f"uncommitted changes under {PREREG_PATHSPEC}:\n{dirty}")
    check_frozen(repo)
