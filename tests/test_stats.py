"""Statistics for the M3 report: two-stage cluster bootstrap, exact sign-flip test, Holm."""

from __future__ import annotations

import pytest

from pg_diag_mcp.bench import stats


def _cfg(rates: list[list[float]]) -> dict[str, list[float]]:
    return {f"s{i:02d}": runs for i, runs in enumerate(rates)}


def test_pass_at_1_weighs_scenarios_equally() -> None:
    o = {"a": [1.0, 1.0, 1.0], "b": [0.0], "c": [1.0, 0.0]}
    assert stats.pass_at_1(o) == pytest.approx((1 + 0 + 0.5) / 3)


def test_bootstrap_degenerate_and_deterministic() -> None:
    ones = _cfg([[1.0] * 3] * 10)
    ci = stats.bootstrap_ci(ones, resamples=500)
    assert (ci.estimate, ci.low, ci.high) == (1.0, 1.0, 1.0)
    mixed = _cfg([[1.0, 0.0, 1.0]] * 5 + [[0.0, 0.0, 1.0]] * 5)
    a = stats.bootstrap_ci(mixed, resamples=2000, seed=7)
    b = stats.bootstrap_ci(mixed, resamples=2000, seed=7)
    assert a == b
    assert a.low < a.estimate < a.high


def test_paired_bootstrap_of_identical_configs_is_zero_width_only_without_run_noise() -> None:
    same = _cfg([[1.0] * 3] * 5 + [[0.0] * 3] * 5)
    ci = stats.paired_bootstrap_ci(same, same, resamples=1000)
    assert (ci.estimate, ci.low, ci.high) == (0.0, 0.0, 0.0)
    noisy = _cfg([[1.0, 0.0, 1.0]] * 10)
    ci = stats.paired_bootstrap_ci(noisy, noisy, resamples=2000)
    assert ci.estimate == 0.0 and ci.low < 0 < ci.high  # run-level resampling adds noise


def test_paired_bootstrap_requires_the_same_scenarios() -> None:
    with pytest.raises(ValueError, match="same scenarios"):
        stats.paired_bootstrap_ci({"a": [1.0]}, {"b": [1.0]})


def test_sign_flip_exact_values() -> None:
    assert stats.sign_flip_test([1.0] * 10) == pytest.approx(2 / 1024)
    assert stats.sign_flip_test([0.0] * 10) == 1.0
    # one positive difference among zeros: every sign pattern ties -> p = 1
    assert stats.sign_flip_test([1.0] + [0.0] * 9) == 1.0
    # [1, 1, -1]: |sum| >= 1 for every pattern -> p = 1
    assert stats.sign_flip_test([1.0, 1.0, -1.0]) == 1.0
    # [1, 1, 1, 1]: only all-plus / all-minus reach 4 -> 2/16
    assert stats.sign_flip_test([1.0, 1.0, 1.0, 1.0]) == pytest.approx(2 / 16)


def test_holm_step_down() -> None:
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert stats.holm({"x": 0.6, "y": 0.7}) == pytest.approx({"x": 1.0, "y": 1.0})


def test_compare_and_holm_in_a_family() -> None:
    a = _cfg([[1.0] * 3] * 10)
    b = _cfg([[0.0] * 3] * 10)
    c = stats.with_holm([stats.compare("h", "A", a, "E", b, resamples=500)])[0]
    assert c.diff.estimate == 1.0 and c.p_value == pytest.approx(2 / 1024)
    assert c.p_holm == pytest.approx(2 / 1024)


def test_simulated_half_width_is_reasonable() -> None:
    med, p90 = stats.simulate_half_width([0.6] * 10, [0.6] * 10, sims=20, resamples=400)
    assert 0.05 < med <= p90 < 0.6
