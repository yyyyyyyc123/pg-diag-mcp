"""Model registry: request parameters per model, locked prices, provider-neutral token usage."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import pytest

from pg_diag_mcp.bench.model_registry import (
    RegistryError,
    TokenUsage,
    load_registry,
    usage_from_response,
)


def test_shipped_registry_loads_and_reasoning_models_send_no_temperature() -> None:
    reg = load_registry()
    assert reg["deepseek-chat"].request_params == {"temperature": 0.0}
    assert reg["deepseek-chat"].reasoning_passback is False
    for name in ("deepseek-reasoner", "deepseek-flash-think", "deepseek-v4-pro-think"):
        assert "temperature" not in reg[name].request_params, name
        assert reg[name].reasoning_passback, name
    for name in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"):
        assert "temperature" not in reg[name].request_params, name


def test_deepseek_usage_splits_cache_hit_and_miss() -> None:
    resp = SimpleNamespace(usage=SimpleNamespace(
        prompt_tokens=1000, completion_tokens=200, prompt_cache_hit_tokens=640,
        prompt_cache_miss_tokens=360,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=150),
    ))
    u = usage_from_response(resp)
    assert u == TokenUsage(1000, 200, 640, 360, 150)


def test_openai_style_usage_derives_misses() -> None:
    resp = {"usage": {"prompt_tokens": 500, "completion_tokens": 10,
                      "prompt_tokens_details": {"cached_tokens": 100}}}
    assert usage_from_response(resp) == TokenUsage(500, 10, 100, 400, 0)
    assert usage_from_response(SimpleNamespace(usage=None)) == TokenUsage()


def test_cost_uses_hit_miss_and_output_prices_and_reports_standard_price() -> None:
    price = load_registry()["deepseek-chat"].price
    u = TokenUsage(prompt_tokens=1_000_000, completion_tokens=1_000_000,
                   cache_hit_tokens=600_000, cache_miss_tokens=400_000)
    expected = 0.6 * price.input_cache_hit + 0.4 * price.input_cache_miss + price.output
    assert price.cost(u) == pytest.approx(expected)
    # Saturday: off-peak all day; the reported (standard) cost does not change, the actual halves.
    saturday = dt.datetime(2026, 12, 12, 8, 0, tzinfo=dt.UTC)
    assert price.tariff_period(saturday) == "off_peak"
    assert price.actual_cost(u, "off_peak") == pytest.approx(expected * 0.5)


@pytest.mark.parametrize(
    ("when", "period"),
    [
        (dt.datetime(2026, 12, 7, 1, 30, tzinfo=dt.UTC), "peak"),  # Monday 01:30
        (dt.datetime(2026, 12, 7, 4, 0, tzinfo=dt.UTC), "off_peak"),  # window end is exclusive
        (dt.datetime(2026, 12, 7, 9, 59, tzinfo=dt.UTC), "peak"),
        (dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC), "off_peak"),
        (dt.datetime(2026, 12, 7, 17, 0, tzinfo=dt.timezone(dt.timedelta(hours=8))), "peak"),  # 09:00 UTC
    ],
)
def test_deepseek_tariff_windows(when: dt.datetime, period: str) -> None:
    assert load_registry()["deepseek-chat"].price.tariff_period(when) == period


def test_prices_without_tariff_are_standard() -> None:
    price = load_registry()["claude-opus-5-5"].price
    assert price.tariff_period(dt.datetime(2026, 12, 7, 2, 0, tzinfo=dt.UTC)) == "standard"


def test_registry_rejects_unknown_price_and_reserved_params(tmp_path: Path) -> None:
    bad = tmp_path / "r.toml"
    bad.write_text('[models.x]\nlitellm_model = "p/x"\nprice = "nope"\n')
    with pytest.raises(RegistryError, match="unknown price"):
        load_registry(bad)
    bad.write_text(
        '[prices.p]\ninput_cache_hit = 1\ninput_cache_miss = 1\noutput = 1\n'
        '[models.x]\nlitellm_model = "p/x"\nprice = "p"\nrequest_params = { model = "y" }\n'
    )
    with pytest.raises(RegistryError, match="may not set"):
        load_registry(bad)
