"""scripts/snapshot_ctl.py (volume import quoting, restart on failure, Compose volume name) and
scripts/dry_run.py --env-file."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import dry_run  # noqa: E402
import snapshot_ctl  # noqa: E402

# ---------------------------------------------------------------- Compose volume name


@pytest.mark.parametrize("dirname,expected", [
    ("pg-diag-mcp", "pg-diag-mcp_pg_diag_pg18_data"),
    ("1", "1_pg_diag_pg18_data"),
    ("My Repo.v2", "myrepov2_pg_diag_pg18_data"),
    ("PG_Diag", "pg_diag_pg_diag_pg18_data"),
    ("__x-y", "x-y_pg_diag_pg18_data"),
])
def test_volume_name_follows_compose_project_naming(tmp_path: Path, dirname: str, expected: str) -> None:
    root = tmp_path / dirname
    root.mkdir()
    assert snapshot_ctl.default_volume_name(root, {}) == expected


def test_compose_project_name_from_environment_wins(tmp_path: Path) -> None:
    root = tmp_path / "checkout"
    root.mkdir()
    (root / ".env").write_text("COMPOSE_PROJECT_NAME=from_file\n", encoding="utf-8")
    assert snapshot_ctl.default_volume_name(root, {"COMPOSE_PROJECT_NAME": "Bench"}) == \
        "bench_pg_diag_pg18_data"
    assert snapshot_ctl.default_volume_name(root, {}) == "from_file_pg_diag_pg18_data"


def test_compose_project_name_in_dotenv_may_be_quoted(tmp_path: Path) -> None:
    root = tmp_path / "checkout"
    root.mkdir()
    (root / ".env").write_text('# c\nexport COMPOSE_PROJECT_NAME="pgdiag"  # note\n', encoding="utf-8")
    assert snapshot_ctl.compose_project_name(root, {}) == "pgdiag"


def test_unusable_directory_name_asks_for_volume(tmp_path: Path) -> None:
    root = tmp_path / "..."
    root.mkdir()
    with pytest.raises(SystemExit, match="--volume"):
        snapshot_ctl.default_volume_name(root, {})


def test_no_hard_coded_local_volume_name_left() -> None:
    assert "1_pg_diag_pg18_data" not in (ROOT / "scripts" / "snapshot_ctl.py").read_text()


@pytest.mark.parametrize("command", ["export-volume", "import-volume"])
def test_main_fills_in_the_derived_volume(command: str, monkeypatch: pytest.MonkeyPatch,
                                          tmp_path: Path) -> None:
    seen: list[str] = []
    monkeypatch.setattr(snapshot_ctl, "default_volume_name", lambda: "proj_pg_diag_pg18_data")
    monkeypatch.setattr(snapshot_ctl, "cmd_export_volume", lambda a: seen.append(a.volume))
    monkeypatch.setattr(snapshot_ctl, "cmd_import_volume", lambda a: seen.append(a.volume))
    # main() builds the parser on each call, so set_defaults picks up the patched functions.
    archive = tmp_path / "a.tar.gz"
    snapshot_ctl.main([command, "--archive", str(archive)])
    snapshot_ctl.main([command, "--archive", str(archive), "--volume", "explicit"])
    assert seen == ["proj_pg_diag_pg18_data", "explicit"]


# ---------------------------------------------------------------- import-volume


def test_archive_name_is_a_positional_argument_not_shell_text() -> None:
    nasty = Path("/snapshots/x; rm -rf ~ $(id).tar.gz")
    cmd = snapshot_ctl.import_volume_command("vol", nasty)
    script_at = cmd.index("-c") + 1
    assert nasty.name not in cmd[script_at]
    assert cmd[script_at] == 'rm -rf /pgdata/* /pgdata/.[!.]* && tar -xzf "/backup/$1" -C /pgdata'
    assert cmd[script_at + 1:] == ["--", nasty.name]
    assert "vol:/pgdata" in cmd and "/snapshots:/backup:ro" in cmd


def test_the_shell_sees_the_name_literally() -> None:
    """Run the same quoting through a real bash: the name is never executed."""
    name = 'b; echo PWNED $(id -u) `id`.tar.gz'
    out = subprocess.run(["bash", "-c", 'printf "%s" "/backup/$1"', "--", name],
                         capture_output=True, text=True, check=True).stdout
    assert out == f"/backup/{name}"


class _Docker:
    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_on = fail_on

    def run(self, cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        if self.fail_on and self.fail_on in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0)

    def compose_actions(self) -> list[str]:
        return [c[2] for c in self.calls if c[:2] == ["docker", "compose"]]


def _args(tmp_path: Path, **kw: Any) -> Any:
    archive = tmp_path / "snap.tar.gz"
    archive.write_bytes(b"")
    return type("Args", (), {"archive": str(archive), "volume": "vol", "container": "c", **kw})()


def test_import_restarts_postgres_when_the_restore_fails(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    docker = _Docker(fail_on="run")
    monkeypatch.setattr(snapshot_ctl.subprocess, "run", docker.run)
    with pytest.raises(subprocess.CalledProcessError):
        snapshot_ctl.cmd_import_volume(_args(tmp_path))
    assert docker.compose_actions() == ["stop", "start"]


def test_import_success_runs_stop_restore_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docker = _Docker()
    monkeypatch.setattr(snapshot_ctl.subprocess, "run", docker.run)
    snapshot_ctl.cmd_import_volume(_args(tmp_path))
    assert [c[1] for c in docker.calls] == ["compose", "run", "compose"]
    assert docker.calls[1][-2:] == ["--", "snap.tar.gz"]


def test_export_restarts_postgres_when_the_archive_fails(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    docker = _Docker(fail_on="run")
    monkeypatch.setattr(snapshot_ctl.subprocess, "run", docker.run)
    with pytest.raises(subprocess.CalledProcessError):
        snapshot_ctl.cmd_export_volume(_args(tmp_path))
    assert docker.compose_actions() == ["stop", "start"]


# ---------------------------------------------------------------- dry_run --env-file


def test_dry_run_loads_the_env_file_before_building_the_runner(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    for k in ("PG_BENCH_APP_DSN", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env"
    env.write_text("PG_BENCH_APP_DSN=postgresql://bench_app:changed@127.0.0.1:54329/postgres\n"
                   "DEEPSEEK_API_KEY=sk-test-not-printed\n", encoding="utf-8")
    seen: dict[str, str | None] = {}

    class _Stop(Exception):
        pass

    def fake_runner() -> Any:
        import os

        seen["app"] = os.environ.get("PG_BENCH_APP_DSN")
        raise _Stop

    monkeypatch.setattr(dry_run, "_runner", fake_runner)
    with pytest.raises(_Stop):
        dry_run.main(["--model", "m", "--scenarios", "dev_001", "--out", str(tmp_path / "out"),
                      "--env-file", str(env)])
    assert seen["app"] == "postgresql://bench_app:changed@127.0.0.1:54329/postgres"
    out = capsys.readouterr().out
    assert "PG_BENCH_APP_DSN" in out and "DEEPSEEK_API_KEY" in out
    assert "sk-test-not-printed" not in out and "changed" not in out  # names only, never values


def test_dry_run_env_file_matches_env_example() -> None:
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "scripts/dry_run.py read it with --env-file .env" in example
    assert "--env-file" in (ROOT / "scripts" / "dry_run.py").read_text(encoding="utf-8")
    assert "PG_BENCH_APP_DSN=" in example
