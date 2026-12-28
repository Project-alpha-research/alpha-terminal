"""The terminal's start picks up a research job that was cut off, before the server takes over."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from alpha_terminal import cli

PORT = "18787"  # the server is a stand-in, so nothing opens this port and it is always free


@pytest.fixture
def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Runs `main` with a stand-in for the server and the job; gives back the order of the two."""
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    # `main` writes this name into the environment when it is empty.
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "http://127.0.0.1:1")

    def run(said: str | Exception) -> list[str]:
        order: list[str] = []

        def resume() -> str:
            order.append("resume")
            if isinstance(said, Exception):
                raise said
            return said

        app = SimpleNamespace(state=SimpleNamespace(alpha_engine=None))
        monkeypatch.setattr(cli, "build_app", lambda: app)
        monkeypatch.setattr(cli, "_say_engine_state", lambda state: None)
        monkeypatch.setattr(cli, "_write_engine_row", lambda app, state: None)
        monkeypatch.setattr(cli, "_enable_user_packages", lambda system: None)
        monkeypatch.setattr(cli.agent, "resume", resume)
        monkeypatch.setattr(cli.uvicorn, "run", lambda *a, **k: order.append("server"))
        assert cli.main(["--no-browser", "--port", PORT]) == 0
        return order

    return run


def test_a_job_that_was_cut_off_goes_on_before_the_server_runs(start, capsys) -> None:
    assert start("It goes on now.") == ["resume", "server"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("ALPHA Terminal -> ")
    assert lines[1] == "Research agent: It goes on now."


def test_without_a_job_to_go_on_with_the_start_says_nothing_of_it(start, capsys) -> None:
    assert start("") == ["resume", "server"]
    out = capsys.readouterr().out
    assert not [line for line in out.splitlines() if line.startswith("Research agent")]


@pytest.mark.parametrize("fault", [OSError("the disk is full"), ValueError("not JSON")])
def test_a_job_that_cannot_go_on_never_stops_the_start(start, capsys, fault) -> None:
    assert start(fault) == ["resume", "server"]
    assert f"WARNING: the research agent could not go on: {fault}" in capsys.readouterr().err
