"""Benchmark matrix: plan, guard, resume and budget logic behind `scripts/run_matrix.py`.

A matrix is models x profiles x scenarios x K repetitions. The plan is shuffled with a fixed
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
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from collections.abc import Iterable, Sequence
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
    if k < 1:
        raise MatrixError("k must be >= 1")
    for name, xs in (("models", models), ("profiles", profiles), ("scenarios", scenarios)):
        if not xs:
            raise MatrixError(f"no {name}")
        if len(set(xs)) != len(xs):
            raise MatrixError(f"duplicate {name}: {list(xs)}")
    trials = [
        PlannedTrial(trial_id(m, p, s, r), m, p, s, r)
        for m in sorted(models) for p in sorted(profiles) for s in sorted(scenarios)
        for r in range(1, k + 1)
    ]
    random.Random(seed).shuffle(trials)
    return trials


def plan_sha256(plan: Sequence[PlannedTrial]) -> str:
    return hashlib.sha256(
        json.dumps([asdict(t) for t in plan], separators=(",", ":")).encode()
    ).hexdigest()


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
        key, value = key.strip(), value.strip().strip('"').strip("'")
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


_BALANCE_MARKERS = ("insufficient balance", "insufficient_balance", "402")


def is_out_of_balance(rec: dict[str, Any]) -> bool:
    reason = str(rec.get("reason") or "").lower()
    return rec.get("status") == "harness_error" and any(m in reason for m in _BALANCE_MARKERS)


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
        }
    except MatrixError as exc:
        return {"error": str(exc)}


def check_frozen(repo: Path) -> None:
    """Tool code outside bench/ must equal m1-freeze (committed and in the working tree)."""
    res = subprocess.run(["git", "diff", "--quiet", FROZEN_TAG, "--", *FROZEN_PATHSPEC],
                         cwd=repo, check=False)
    if res.returncode != 0:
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
