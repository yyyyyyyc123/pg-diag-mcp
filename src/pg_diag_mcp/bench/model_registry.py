"""Model registry for benchmark runs: per-model request parameters and locked prices.

The registry lives in `model_registry.toml` next to this module (see the comments there for the
format). Costs are computed by the harness from the provider's own token counts, never from a
client library's price table, so a report is reproducible from the trial logs alone:

    cost = cache_hit * price.input_cache_hit + cache_miss * price.input_cache_miss
           + completion * price.output                      (USD per 1M tokens)

`completion` includes reasoning tokens. The reported cost always uses the standard (full) price;
`tariff_period` records what a time-of-day tariff would actually have charged.
"""

from __future__ import annotations

import datetime as dt
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_REGISTRY = Path(__file__).with_name("model_registry.toml")


class RegistryError(ValueError):
    pass


@dataclass(frozen=True)
class Price:
    key: str
    input_cache_hit: float
    input_cache_miss: float
    output: float
    currency: str = "USD"
    off_peak_factor: float = 1.0
    peak_windows_utc: tuple[tuple[int, int], ...] = ()
    peak_weekdays: tuple[int, ...] = ()
    source: str = ""
    retrieved: str = ""

    def tariff_period(self, when: dt.datetime) -> str:
        """`standard` when the price has no time-of-day tariff, else `peak` / `off_peak` for a
        UTC timestamp. Public holidays (off-peak for DeepSeek) are not modelled: such a request
        is reported as `peak`, which only matters for the informational actual-cost figure."""
        if self.off_peak_factor >= 1.0 or not self.peak_windows_utc:
            return "standard"
        utc = when.astimezone(dt.UTC)
        if self.peak_weekdays and utc.weekday() not in self.peak_weekdays:
            return "off_peak"
        hour = utc.hour + utc.minute / 60
        return "peak" if any(a <= hour < b for a, b in self.peak_windows_utc) else "off_peak"

    def cost(self, usage: TokenUsage) -> float:
        """Standard-price USD for one response's usage."""
        return (
            usage.cache_hit_tokens * self.input_cache_hit
            + usage.cache_miss_tokens * self.input_cache_miss
            + usage.completion_tokens * self.output
        ) / 1_000_000

    def actual_cost(self, usage: TokenUsage, period: str) -> float:
        return self.cost(usage) * (self.off_peak_factor if period == "off_peak" else 1.0)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    litellm_model: str
    price: Price
    request_params: Mapping[str, Any] = field(default_factory=dict)
    reasoning_passback: bool = False
    notes: str = ""

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "litellm_model": self.litellm_model,
            "request_params": dict(self.request_params),
            "reasoning_passback": self.reasoning_passback,
            "price": {
                "key": self.price.key,
                "input_cache_hit": self.price.input_cache_hit,
                "input_cache_miss": self.price.input_cache_miss,
                "output": self.price.output,
                "currency": self.price.currency,
                "off_peak_factor": self.price.off_peak_factor,
                "source": self.price.source,
                "retrieved": self.price.retrieved,
            },
            "notes": self.notes,
        }


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    reasoning_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.cache_hit_tokens + other.cache_hit_tokens,
            self.cache_miss_tokens + other.cache_miss_tokens,
            self.reasoning_tokens + other.reasoning_tokens,
        )


def _get(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def usage_from_response(resp: Any) -> TokenUsage:
    """Token counts of one chat-completion response, provider-neutral.

    Cache hits: DeepSeek's `prompt_cache_hit_tokens`, else OpenAI-style
    `prompt_tokens_details.cached_tokens`. Cache misses: DeepSeek's `prompt_cache_miss_tokens`,
    else prompt - hits. Reasoning: `completion_tokens_details.reasoning_tokens` when reported.
    """
    u = _get(resp, "usage")
    if u is None:
        return TokenUsage()
    prompt = _int(_get(u, "prompt_tokens"))
    completion = _int(_get(u, "completion_tokens"))
    hit = _int(_get(u, "prompt_cache_hit_tokens"))
    if not hit:
        hit = _int(_get(_get(u, "prompt_tokens_details"), "cached_tokens"))
    miss_raw = _get(u, "prompt_cache_miss_tokens")
    miss = _int(miss_raw) if miss_raw is not None else max(prompt - hit, 0)
    reasoning = _int(_get(_get(u, "completion_tokens_details"), "reasoning_tokens"))
    return TokenUsage(prompt, completion, hit, miss, reasoning)


def _price(key: str, raw: Mapping[str, Any]) -> Price:
    try:
        return Price(
            key=key,
            input_cache_hit=float(raw["input_cache_hit"]),
            input_cache_miss=float(raw["input_cache_miss"]),
            output=float(raw["output"]),
            currency=str(raw.get("currency", "USD")),
            off_peak_factor=float(raw.get("off_peak_factor", 1.0)),
            peak_windows_utc=tuple((int(a), int(b)) for a, b in raw.get("peak_windows_utc", [])),
            peak_weekdays=tuple(int(d) for d in raw.get("peak_weekdays", [])),
            source=str(raw.get("source", "")),
            retrieved=str(raw.get("retrieved", "")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise RegistryError(f"price {key!r}: {exc}") from exc


_FORBIDDEN_PARAMS = {"model", "messages", "tools"}


def load_registry(path: str | Path = DEFAULT_REGISTRY) -> dict[str, ModelSpec]:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    prices = {k: _price(k, v) for k, v in (raw.get("prices") or {}).items()}
    out: dict[str, ModelSpec] = {}
    for name, m in (raw.get("models") or {}).items():
        price_key = m.get("price")
        if price_key not in prices:
            raise RegistryError(f"model {name!r}: unknown price {price_key!r}")
        params = dict(m.get("request_params") or {})
        bad = _FORBIDDEN_PARAMS & set(params)
        if bad:
            raise RegistryError(f"model {name!r}: request_params may not set {sorted(bad)}")
        if not m.get("litellm_model"):
            raise RegistryError(f"model {name!r}: litellm_model is required")
        out[name] = ModelSpec(
            name=name,
            litellm_model=str(m["litellm_model"]),
            price=prices[price_key],
            request_params=params,
            reasoning_passback=bool(m.get("reasoning_passback", False)),
            notes=str(m.get("notes", "")),
        )
    return out


def get_model(name: str, path: str | Path = DEFAULT_REGISTRY) -> ModelSpec:
    reg = load_registry(path)
    if name not in reg:
        raise RegistryError(f"unknown model {name!r}; registered: {sorted(reg)}")
    return reg[name]
