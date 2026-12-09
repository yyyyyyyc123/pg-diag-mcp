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


def test_balance_check_reads_the_unwrapped_http_status() -> None:
    from pg_diag_mcp.bench.matrix import is_out_of_balance

    assert is_out_of_balance(_rec("m__A__s__r1", "harness_error",
                                  reason="APIError (HTTP 402): boom [in ExceptionGroup]"))
    assert is_out_of_balance(_rec("m__A__s__r1", "harness_error", reason="Payment Required"))
    # a number that merely contains 402 is not a balance error
    assert not is_out_of_balance(_rec("m__A__s__r1", "harness_error",
                                      reason="rewrite rejected for params [34021]"))
    assert not is_out_of_balance(_rec("m__A__s__r1", "harness_error",
                                      reason="ServiceUnavailableError (HTTP 503): overloaded"))


def test_trailing_harness_errors() -> None:
    from pg_diag_mcp.bench.matrix import trailing_harness_errors

    recs = [_rec("m__A__s1__r1", "harness_error"), _rec("m__A__s2__r1", "pass"),
            _rec("m__A__s3__r1", "harness_error"), _rec("m__A__s4__r1", "harness_error")]
    assert trailing_harness_errors(recs) == 2
    assert trailing_harness_errors(recs[:2]) == 0
    assert trailing_harness_errors([]) == 0


def test_failed_trials_are_retried_after_fresh_ones() -> None:
    from pg_diag_mcp.bench.matrix import next_trial

    plan = build_plan(["m"], ["A"], ["s1", "s2", "s3"], 1, seed=0)
    first = next_trial(plan, [], max_retries=2)
    assert first == plan[0]
    records = [_rec(first.trial_id, "harness_error", 0.0, 0)]
    second = next_trial(plan, records, max_retries=2)
    assert second == plan[1]  # not the failed one again
    records += [_rec(plan[1].trial_id, "pass"), _rec(plan[2].trial_id, "fail")]
    assert next_trial(plan, records, max_retries=2) == first  # retried once the rest are done
    records += [_rec(first.trial_id, "harness_error", 0.0, 0)] * 2
    assert next_trial(plan, records, max_retries=2) is None  # retries used up


def _load_run_matrix() -> Any:
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_matrix.py"
    spec = importlib.util.spec_from_file_location("run_matrix_under_test", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(("limit", "expected_rc", "expected_records"), [(3, 3, 3), (0, 0, 15)])
def test_run_matrix_halts_after_consecutive_harness_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int, expected_rc: int,
    expected_records: int,
) -> None:
    """A provider outage (every request fails) pauses the matrix after `limit` errors in a row,
    each on a different trial, so no trial's retries are used up; 0 disables the stop."""
    from pg_diag_mcp.bench.agent_runner import TrialRecord

    rm = _load_run_matrix()
    calls: list[str] = []

    def fake_run_trial(runner: Any, scenario: Any, **kw: Any) -> TrialRecord:
        calls.append(kw["trial_id"])
        return TrialRecord(
            model="m", profile=kw["profile"], scenario_id=scenario.id, root_cause_expected="x",
            status="harness_error", root_cause_submitted=None, root_cause_correct=None,
            fix_type=None, reduction_pct=None, steps=0, tool_calls=0, invalid_tool_calls=0,
            prompt_tokens=0, completion_tokens=0, cached_tokens=0, cost_usd=0.0, wall_s=0.1,
            reason="APIConnectionError (HTTP 503): down [in ExceptionGroup]",
            model_name=kw["spec"].name, rep=kw["rep"], trial_id=kw["trial_id"],
        )

    monkeypatch.setattr(rm, "frozen_code_matches", lambda repo: True)
    monkeypatch.setattr(rm, "_runner", lambda: object())
    monkeypatch.setattr(rm, "run_trial", fake_run_trial)
    out = tmp_path / "run"
    rc = rm.main(["--models", "deepseek-flash-nothink", "--profiles", "A", "--split", "dev",
                  "--scenarios", "dev_001", "--k", "5", "--max-cost-usd", "1",
                  "--max-consecutive-errors", str(limit), "--out", str(out)])
    assert rc == expected_rc
    lines = (out / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == expected_records == len(calls)
    if limit:
        assert len(set(calls)) == limit  # three different trials, one attempt each
    else:
        assert len(set(calls)) == 5  # 5 trials x (1 + 2 retries), then nothing is pending


def _git_repo(tmp_path: Path) -> Path:
    import subprocess

    repo = tmp_path / "repo"
    tool = repo / "src" / "pg_diag_mcp"
    (tool / "bench").mkdir(parents=True)
    (tool / "safety.py").write_text("FROZEN = 1\n")
    (tool / "bench" / "runner.py").write_text("x = 1\n")

    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo,
                       check=True, capture_output=True)

    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "freeze")
    git("tag", "m1-freeze")
    return repo


def test_freeze_ignores_added_files_and_bench_but_not_edits(tmp_path: Path) -> None:
    from pg_diag_mcp.bench.matrix import check_frozen, frozen_code_matches

    repo = _git_repo(tmp_path)
    tool = repo / "src" / "pg_diag_mcp"
    assert frozen_code_matches(repo)
    (tool / "bench" / "runner.py").write_text("x = 2\n")  # harness: not frozen
    (tool / "web").mkdir()
    (tool / "web" / "app.py").write_text("y = 1\n")  # added after the freeze: not frozen
    assert frozen_code_matches(repo)
    check_frozen(repo)
    (tool / "safety.py").write_text("FROZEN = 2\n")  # an edit to frozen tool code
    assert not frozen_code_matches(repo)
    with pytest.raises(MatrixError):
        check_frozen(repo)


def test_dev_run_on_changed_tool_code_is_allowed_with_a_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from pg_diag_mcp.bench.agent_runner import TrialRecord

    rm = _load_run_matrix()
    calls: list[str] = []

    def fake_run_trial(runner: Any, scenario: Any, **kw: Any) -> TrialRecord:
        calls.append(kw["trial_id"])
        return TrialRecord(
            model="m", profile=kw["profile"], scenario_id=scenario.id, root_cause_expected="x",
            status="harness_error", root_cause_submitted=None, root_cause_correct=None,
            fix_type=None, reduction_pct=None, steps=0, tool_calls=0, invalid_tool_calls=0,
            prompt_tokens=0, completion_tokens=0, cached_tokens=0, cost_usd=0.0, wall_s=0.1,
            reason="stub", model_name=kw["spec"].name, rep=kw["rep"], trial_id=kw["trial_id"],
        )

    monkeypatch.setattr(rm, "frozen_code_matches", lambda repo: False)
    monkeypatch.setattr(rm, "_runner", lambda: object())
    monkeypatch.setattr(rm, "run_trial", fake_run_trial)
    rm.main(["--models", "deepseek-flash-nothink", "--profiles", "A", "--split", "dev",
             "--scenarios", "dev_001", "--k", "1", "--max-cost-usd", "1",
             "--max-consecutive-errors", "1", "--out", str(tmp_path / "d")])
    assert calls, "a dev run on post-M3 tool code must run"
    assert "not comparable with the published M3 run" in capsys.readouterr().err
    # The blind split still requires the pre-registration tag and unchanged tool code.
    rc = rm.main(["--models", "deepseek-flash-nothink", "--profiles", "A", "--split", "blind",
                  "--k", "1", "--max-cost-usd", "1", "--out", str(tmp_path / "b")])
    assert rc == 2
    assert "--prereg-tag" in capsys.readouterr().err
