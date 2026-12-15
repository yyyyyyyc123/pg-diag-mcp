"""0.1.4 polish: no default DSN, declared runtime dependencies, CI covers every declared Python."""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

import pytest

from pg_diag_mcp import cli
from pg_diag_mcp.config import MISSING_DSN_MESSAGE, ServerConfig

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- no default DSN


@pytest.mark.parametrize("env_value", [None, "", "   "])
def test_from_env_without_a_dsn_is_a_clear_error(env_value: str | None,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    if env_value is None:
        monkeypatch.delenv("PG_DIAG_DSN", raising=False)
    else:
        monkeypatch.setenv("PG_DIAG_DSN", env_value)
    with pytest.raises(ValueError, match="pass --dsn or set PG_DIAG_DSN"):
        ServerConfig.from_env()


def test_from_env_takes_the_override_then_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PG_DIAG_DSN", "postgresql://ro:pw@env/db")
    assert ServerConfig.from_env().dsn == "postgresql://ro:pw@env/db"
    assert ServerConfig.from_env(dsn_override="postgresql://ro:pw@arg/db").dsn == \
        "postgresql://ro:pw@arg/db"


def test_no_code_path_falls_back_to_bench_template() -> None:
    for name in ("config.py", "cli.py"):
        text = (ROOT / "src" / "pg_diag_mcp" / name).read_text(encoding="utf-8")
        assert "/bench_template" not in text, name
    assert "bench_template" not in MISSING_DSN_MESSAGE


def test_cli_without_a_dsn_exits_at_once_with_usage_error(monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("PG_DIAG_DSN", raising=False)
    started: list[object] = []
    monkeypatch.setattr(cli, "create_mcp_server", lambda cfg: started.append(cfg))
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    out = capsys.readouterr()
    assert exc.value.code == 2 and not started
    assert "pass --dsn or set PG_DIAG_DSN" in out.err
    assert out.out == ""  # stdout is the stdio protocol channel


def test_cli_reports_malformed_settings_as_usage_errors(monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("PG_DIAG_STATEMENT_TIMEOUT_MS", "5")
    with pytest.raises(SystemExit) as exc:
        cli.main(["--dsn", "postgresql://ro:pw@h/db"])
    assert exc.value.code == 2
    assert "statement_timeout_ms" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["5", "0", "-1"])
def test_cli_reports_an_invalid_timeout_flag_as_a_usage_error(
        value: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("PG_DIAG_STATEMENT_TIMEOUT_MS", raising=False)
    started: list[object] = []
    monkeypatch.setattr(cli, "create_mcp_server", lambda cfg: started.append(cfg))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--dsn", "postgresql://ro:pw@h/db", "--statement-timeout-ms", value])
    out = capsys.readouterr()
    assert exc.value.code == 2 and not started
    assert f"statement_timeout_ms must be an integer >= 100 ms, got {value}" in out.err
    assert "Traceback" not in out.err and out.out == ""


def test_cli_flags_still_apply_when_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list = []
    monkeypatch.setattr(cli, "create_mcp_server",
                        lambda cfg: started.append(cfg) or type("S", (), {"run": lambda s, transport: None})())
    cli.main(["--dsn", "postgresql://ro:pw@h/db", "--statement-timeout-ms", "250", "--profile", "E",
              "--allow-write-analyze"])
    (cfg,) = started
    assert (cfg.statement_timeout_ms, cfg.ablation_profile, cfg.allow_write_analyze) == (250, "E", True)


# ---------------------------------------------------------------- dependencies


def _requirement_names(reqs: list[str]) -> set[str]:
    return {re.split(r"[\s;<>=!~\[]", r, maxsplit=1)[0].lower().replace("_", "-") for r in reqs}


# import name -> distribution name, where they differ
_DIST = {"psycopg_pool": "psycopg", "sse_starlette": "sse-starlette"}


def test_every_third_party_import_in_the_package_is_declared() -> None:
    """Nothing may work only because another dependency happens to pull it in."""
    project = PYPROJECT["project"]
    declared = _requirement_names(project["dependencies"])
    for extra in project["optional-dependencies"].values():
        declared |= _requirement_names(extra)
    stdlib = set(sys.stdlib_module_names)
    missing: dict[str, str] = {}
    for f in (ROOT / "src" / "pg_diag_mcp").rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if top in stdlib or top == "pg_diag_mcp":
                    continue
                if _DIST.get(top, top).replace("_", "-") not in declared:
                    missing[top] = str(f.relative_to(ROOT))
    assert not missing, missing


def test_web_console_dependencies_are_core_not_extras() -> None:
    """Replay needs no extra (README), so the server it runs on must come with the package."""
    core = _requirement_names(PYPROJECT["project"]["dependencies"])
    assert {"starlette", "sse-starlette", "uvicorn"} <= core


def test_matplotlib_is_gone_and_unused() -> None:
    extras = PYPROJECT["project"]["optional-dependencies"]
    assert all("matplotlib" not in r for reqs in extras.values() for r in reqs)
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "matplotlib"' not in lock
    for f in [*(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]:
        assert "matplotlib" not in f.read_text(encoding="utf-8"), f


# ---------------------------------------------------------------- CI


# Read as text: PyYAML is not a declared dependency of this project.
CI = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")


def test_ci_tests_every_declared_python_version() -> None:
    classifiers = PYPROJECT["project"]["classifiers"]
    declared = sorted(c.rsplit(" :: ", 1)[1] for c in classifiers
                      if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c))
    floor = PYPROJECT["project"]["requires-python"].removeprefix(">=")
    line = re.search(r"^\s*python-version: \[([^\]]*)\]", CI, re.M)
    assert line, "no python-version matrix in ci.yml"
    matrix = sorted(v.strip().strip('"') for v in line.group(1).split(","))
    assert matrix == declared and floor in matrix
    assert "python-version: ${{ matrix.python-version }}" in CI


def test_ci_install_fails_on_a_stale_lock_file() -> None:
    install = re.search(r"- name: Install\n\s*run: (.+)", CI)
    assert install and "--locked" in install.group(1) and "--frozen" not in install.group(1)
