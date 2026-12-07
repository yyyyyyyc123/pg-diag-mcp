"""Benchmark matrix: shuffled plan, resume, retry and budget rules, env-file loading, report."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from pg_diag_mcp.bench.matrix import (
    MatrixError,
    budget_allows,
    build_plan,
    final_records,
    load_env_file,
    pending,
    plan_sha256,
)
from pg_diag_mcp.bench.report import (
    config_rows,
    error_recovery,
    hypothesis_results,
    render_markdown,
)


def test_plan_is_complete_shuffled_and_reproducible() -> None:
    p1 = build_plan(["m2", "m1"], ["A", "E"], ["s1", "s2", "s3"], 3, seed=1)
    p2 = build_plan(["m1", "m2"], ["E", "A"], ["s3", "s1", "s2"], 3, seed=1)
    assert len(p1) == 2 * 2 * 3 * 3 and len({t.trial_id for t in p1}) == len(p1)
    assert p1 == p2 and plan_sha256(p1) == plan_sha256(p2)  # input order does not matter
    assert plan_sha256(build_plan(["m1", "m2"], ["A", "E"], ["s1", "s2", "s3"], 3, seed=2)) != plan_sha256(p1)
    ordered = sorted(p1, key=lambda t: (t.model, t.profile, t.scenario, t.rep))
    assert p1 != ordered


def test_plan_rejects_duplicates_and_zero_k() -> None:
    with pytest.raises(MatrixError):
        build_plan(["m"], ["A", "A"], ["s"], 1, 0)
    with pytest.raises(MatrixError):
        build_plan(["m"], ["A"], ["s"], 0, 0)


def _rec(tid: str, status: str, cost: float = 0.01, responses: int = 3, **kw: Any) -> dict[str, Any]:
    model, profile, scenario, rep = tid.split("__")
    return {"trial_id": tid, "status": status, "cost_usd": cost, "model_responses": responses,
            "model_name": model, "profile": profile, "scenario_id": scenario, "rep": int(rep[1:]),
            **kw}


def test_only_ungraded_harness_errors_are_retried() -> None:
    plan = build_plan(["m"], ["A"], ["s1", "s2", "s3", "s4"], 1, seed=0)
    ids = {t.scenario: t.trial_id for t in plan}
    records = [
        _rec(ids["s1"], "harness_error", cost=0.0, responses=0),
        _rec(ids["s2"], "harness_error", responses=4),  # provider error mid-run: re-run too
        _rec(ids["s3"], "pass"),
        _rec(ids["s4"], "unsubmitted"),  # a model outcome: final
    ]
    todo = {t.scenario for t in pending(plan, records, max_retries=2)}
    assert todo == {"s1", "s2"}
    records += [_rec(ids["s1"], "harness_error", 0.0, 0), _rec(ids["s1"], "harness_error", 0.0, 0)]
    assert {t.scenario for t in pending(plan, records, max_retries=2)} == {"s2"}  # s1 used up
    records.append(_rec(ids["s2"], "fail"))
    assert pending(plan, records, max_retries=2) == []
    assert final_records(records)[ids["s2"]]["status"] == "fail"
    records.append(_rec(ids["s1"], "pass"))
    assert final_records(records)[ids["s1"]]["status"] == "pass"


def test_out_of_balance_is_recognised() -> None:
    from pg_diag_mcp.bench.matrix import is_out_of_balance

    rec = _rec("m__A__s__r1", "harness_error",
               reason="APIError: DeepseekException - Insufficient Balance (402)")
    assert is_out_of_balance(rec)
    assert not is_out_of_balance(_rec("m__A__s__r1", "harness_error", reason="timeout"))
    assert not is_out_of_balance(_rec("m__A__s__r1", "fail", reason="402 blocks"))


def test_budget_uses_the_most_expensive_trial_of_the_model() -> None:
    recs = [_rec("m__A__s__r1", "pass", cost=0.30), _rec("m__A__s__r2", "pass", cost=0.10)]
    ok, remaining = budget_allows(recs, "m", 1.0, first_trial_estimate=0.05)
    assert ok and remaining == pytest.approx(0.60)
    ok, _ = budget_allows(recs, "m", 0.65, first_trial_estimate=0.05)
    assert not ok  # 0.25 left < 0.30
    ok, _ = budget_allows(recs, "other", 0.65, first_trial_estimate=0.20)
    assert ok  # first trial of another model: the estimate decides


def test_env_file_sets_missing_variables_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BENCH_TEST_KEY", raising=False)
    monkeypatch.setenv("BENCH_TEST_KEEP", "env")
    f = tmp_path / ".env"
    f.write_text("# c\nexport BENCH_TEST_KEY='sk-x'\nBENCH_TEST_KEEP=file\n\nnot a line\n")
    names = load_env_file(f)
    assert names == ["BENCH_TEST_KEY"]
    assert os.environ["BENCH_TEST_KEY"] == "sk-x" and os.environ["BENCH_TEST_KEEP"] == "env"
    monkeypatch.delenv("BENCH_TEST_KEY")


def test_error_recovery_window() -> None:
    ev = [
        {"type": "tool", "name": "a", "is_error": True},
        {"type": "model"},
        {"type": "tool", "name": "b", "is_error": False},
        {"type": "tool", "name": "a", "is_error": False},  # within 2 tool events: recovered
        {"type": "tool", "name": "c", "is_error": True},
        {"type": "tool", "name": "x", "is_error": False},
        {"type": "tool", "name": "y", "is_error": False},
        {"type": "tool", "name": "c", "is_error": False},  # 3rd event after: not recovered
    ]
    assert error_recovery(ev) == (2, 1)


def test_report_scores_excludes_and_tests_hypotheses(tmp_path: Path) -> None:
    rows = []
    for s in range(4):
        for r in (1, 2):
            rows.append(_rec(f"m__A__s{s}__r{r}", "pass", reduction_pct=90.0))
            rows.append(_rec(f"m__E__s{s}__r{r}", "fail" if s < 3 else "pass"))
    rows.append(_rec("m__E__s0__r3", "ungradable"))
    for row in rows:
        row.update(root_cause_correct=row["status"] == "pass", steps=5, tool_calls=4,
                   invalid_tool_calls=1, prompt_tokens=100, completion_tokens=10,
                   reduction_pct=row.get("reduction_pct"))
    (tmp_path / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "h.toml").write_text(
        '[[comparison]]\nname = "H1"\nfamily = "H1"\na = "m:A"\nb = "m:E"\nmargin = -0.15\n'
    )
    cfg, excluded, retries = config_rows(tmp_path, resamples=300)
    by = {r.config: r for r in cfg}
    assert by["m:A"].pass_at_1.estimate == 1.0 and by["m:E"].pass_at_1.estimate == 0.25
    assert by["m:E"].excluded == 1 and [r["status"] for r in excluded] == ["ungradable"]
    assert by["m:A"].invalid_call_rate == 0.25 and by["m:A"].median_reduction_pass == 90.0
    hyp = hypothesis_results(tmp_path, tmp_path / "h.toml", resamples=300)
    assert hyp[0]["diff"] == pytest.approx(0.75) and hyp[0]["non_inferior"] is True
    # differences [1, 1, 1, 0]: |sum| >= 3 only with the three ones all of one sign -> 4 / 16
    assert hyp[0]["p"] == pytest.approx(4 / 16)
    md = render_markdown(cfg, hyp, excluded, retries)
    assert "m:A" in md and "H1" in md


def test_per_model_profiles_in_one_shuffled_plan() -> None:
    from pg_diag_mcp.bench.matrix import build_plan_by_model, parse_model_profiles

    mp = parse_model_profiles(["flash", "pro"], ["A", "B", "C", "D", "E"], ["pro=A,E"])
    assert mp == {"flash": ["A", "B", "C", "D", "E"], "pro": ["A", "E"]}
    plan = build_plan_by_model(mp, [f"s{i}" for i in range(10)], 3, seed=20261207)
    assert len(plan) == 5 * 30 + 2 * 30
    assert {t.profile for t in plan if t.model == "pro"} == {"A", "E"}
    models_in_first_half = {t.model for t in plan[:30]}
    assert models_in_first_half == {"flash", "pro"}  # interleaved, not blocked by model
    # same mapping in another order -> identical plan
    again = build_plan_by_model({"pro": ["E", "A"], "flash": list("EDCBA")},
                                [f"s{i}" for i in range(9, -1, -1)], 3, seed=20261207)
    assert plan_sha256(again) == plan_sha256(plan)
    # equal profiles for every model -> the same plan as build_plan
    assert build_plan_by_model({"m": ["A", "E"]}, ["s"], 2, 1) == build_plan(["m"], ["A", "E"], ["s"], 2, 1)
    with pytest.raises(MatrixError, match="not in --models"):
        parse_model_profiles(["flash"], ["A"], ["pro=A"])
    with pytest.raises(MatrixError, match="lists no profile"):
        parse_model_profiles(["flash"], ["A"], ["flash="])


def test_report_added_index_size_and_custom_ci_level(tmp_path: Path) -> None:
    rows = []
    for s, (fix, size) in enumerate([("index", 10 * 2**20), ("index", 30 * 2**20), ("rewrite", None)]):
        rows.append(_rec(f"m__A__s{s}__r1", "pass", fix_type=fix, added_index_bytes=size))
        rows.append(_rec(f"m__E__s{s}__r1", "fail", fix_type="index", added_index_bytes=99 * 2**20))
    for row in rows:
        row.update(root_cause_correct=True, steps=5, tool_calls=4, invalid_tool_calls=0,
                   prompt_tokens=100, completion_tokens=10, reduction_pct=95.0)
    (tmp_path / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg, _, _ = config_rows(tmp_path, resamples=200)
    by = {r.config: r for r in cfg}
    assert by["m:A"].index_passes == 2 and by["m:A"].median_added_index_mb == pytest.approx(20.0)
    assert by["m:E"].median_added_index_mb is None  # failing index fixes are not counted
    (tmp_path / "h.toml").write_text(
        '[[comparison]]\nname = "x"\na = "m:A"\nb = "m:E"\nmargin = -0.25\nlevel = 0.9833\n'
    )
    hyp = hypothesis_results(tmp_path, tmp_path / "h.toml", resamples=200)
    assert hyp[0]["level"] == pytest.approx(0.9833)
    assert "20.0 (n=2)" in render_markdown(cfg, hyp, [], [])


def test_fixed_sequence_gate(tmp_path: Path) -> None:
    rows = []
    for s in range(6):
        for prof, status in (("A", "pass"), ("E", "pass"), ("X", "fail")):
            rows.append(_rec(f"m__{prof}__s{s}__r1", status))
    for row in rows:
        row.update(root_cause_correct=True, steps=1, tool_calls=1, invalid_tool_calls=0,
                   prompt_tokens=1, completion_tokens=1, reduction_pct=None)
    (tmp_path / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "h.toml").write_text(
        '[[comparison]]\nname = "s1"\nfamily = "F"\nsequence = 1\na = "m:A"\nb = "m:E"\nmargin = -0.25\n'
        '[[comparison]]\nname = "s2"\nfamily = "F"\nsequence = 2\na = "m:X"\nb = "m:E"\nmargin = -0.25\n'
        '[[comparison]]\nname = "s3"\nfamily = "F"\nsequence = 3\na = "m:A"\nb = "m:A"\nmargin = -0.25\n'
    )
    hyp = {h["name"]: h for h in hypothesis_results(tmp_path, tmp_path / "h.toml", resamples=200)}
    assert hyp["s1"]["confirmed"] is True
    assert hyp["s2"]["non_inferior"] is False and hyp["s2"]["confirmed"] is False
    # s3 holds on its own, but the sequence stopped at s2
    assert hyp["s3"]["non_inferior"] is True and hyp["s3"]["confirmed"] is False
