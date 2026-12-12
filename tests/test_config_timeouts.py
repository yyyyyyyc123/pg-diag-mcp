"""ServerConfig refuses timeouts that would switch off (0) or break (negative) the sandbox."""

from __future__ import annotations

from dataclasses import replace

import pytest

from pg_diag_mcp.config import MIN_TIMEOUT_MS, ServerConfig

DSN = "postgresql://mcp_readonly:pw@localhost/test"


@pytest.mark.parametrize("field", ["statement_timeout_ms", "lock_timeout_ms"])
@pytest.mark.parametrize("value", [0, -1, -5000, MIN_TIMEOUT_MS - 1])
def test_too_small_timeouts_are_rejected(field: str, value: int) -> None:
    with pytest.raises(ValueError, match=field):
        ServerConfig(dsn=DSN, **{field: value})


@pytest.mark.parametrize("field", ["statement_timeout_ms", "lock_timeout_ms"])
@pytest.mark.parametrize("value", [True, 1.5, "1000", None])
def test_non_integer_timeouts_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        ServerConfig(dsn=DSN, **{field: value})


@pytest.mark.parametrize("field", ["statement_timeout_ms", "lock_timeout_ms"])
def test_minimum_and_defaults_are_accepted(field: str) -> None:
    cfg = ServerConfig(dsn=DSN, **{field: MIN_TIMEOUT_MS})
    assert getattr(cfg, field) == MIN_TIMEOUT_MS
    default = ServerConfig(dsn=DSN)
    assert default.statement_timeout_ms >= MIN_TIMEOUT_MS
    assert default.lock_timeout_ms >= MIN_TIMEOUT_MS


def test_cli_override_through_replace_is_checked_too() -> None:
    """cli.py applies --statement-timeout-ms with dataclasses.replace()."""
    with pytest.raises(ValueError):
        replace(ServerConfig(dsn=DSN), statement_timeout_ms=0)


@pytest.mark.parametrize("env", ["PG_DIAG_STATEMENT_TIMEOUT_MS", "PG_DIAG_LOCK_TIMEOUT_MS"])
def test_env_zero_timeout_is_rejected(env: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(env, "0")
    with pytest.raises(ValueError):
        ServerConfig.from_env(dsn_override=DSN)
