"""The page knows Claude is signed in and carries our three scripts, tested over HTTP.

`claude` is a small shell script first on PATH that writes down how it was started, so no case
reads a real sign-in. HOME is a temporary folder: their own check finds no credentials file there,
which is what a Mac looks like to it.
"""

from __future__ import annotations

import logging
from pathlib import Path

import lse_terminal
import pytest
from alpha_terminal.assistant_claude import front_routes
from alpha_terminal.launcher import build_app
from fastapi.testclient import TestClient
from lse_terminal.engine import server

INDEX = (Path(lse_terminal.__file__).parent / "ui" / "static" / "index.html").read_bytes()
TAGS = b'<script src="/api/alpha/assistant.js"></script>\n<script src="/api/alpha/ui.js"></script>'
AFTER_TAG = b'<script src="/api/alpha/after.js"></script>'
THEIR_TAG = b'<script src="./app.js"></script>'
UI_FOLDER = Path(__file__).resolve().parents[1] / "widgets" / "ui"
SIGNED_IN = """echo '{"loggedIn": true, "email": "someone@example.com"}'"""


@pytest.fixture(autouse=True)
def _own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("BRUE_CONNECT_HOME", str(tmp_path / "brue-connect"))
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")


def fake_claude(tmp_path: Path, script: str) -> Path:
    """Install the fake program; the returned file holds one line for each time it was started."""
    calls = tmp_path / "calls"
    program = tmp_path / "bin" / "claude"
    program.write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\n{script}\n')
    program.chmod(0o755)
    return calls


def client_of(app) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1")


def their_answer_client(limit: float) -> TestClient:
    app = server.create_app()
    app.router.routes[0:0] = front_routes(app, limit=limit)
    return client_of(app)


def claude_of(client: TestClient) -> dict:
    res = client.get("/api/ai/status")
    assert res.status_code == 200
    return res.json()["meta"]["claude"]


@pytest.mark.parametrize(("printed", "authed"), [("true", True), ("false", False)])
def test_the_sign_in_state_is_the_one_claude_reports(tmp_path: Path, printed, authed) -> None:
    fake_claude(tmp_path, f"""echo '{{"loggedIn": {printed}}}'""")
    claude = claude_of(client_of(build_app()))
    assert claude["installed"] is True
    assert claude["authed"] is authed


@pytest.mark.parametrize(
    "script",
    [
        SIGNED_IN + "; exit 1",
        "echo Logged in",
        """echo '{"loggedIn": "yes"}'""",
        "echo '[true]'",
        "exec sleep 5",
    ],
    ids=["exit-1", "text", "not-a-boolean", "not-an-object", "too-slow"],
)
def test_a_failed_check_leaves_their_answer(tmp_path: Path, script: str) -> None:
    fake_claude(tmp_path, script)
    assert claude_of(their_answer_client(limit=0.5))["authed"] is False


def test_two_calls_inside_15_seconds_start_the_program_once(tmp_path: Path) -> None:
    calls = fake_claude(tmp_path, SIGNED_IN)
    client = client_of(build_app())
    assert claude_of(client)["authed"] is True
    assert claude_of(client)["authed"] is True
    assert calls.read_text().splitlines().count("auth status") == 1


def test_the_output_is_never_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    fake_claude(tmp_path, SIGNED_IN)
    with caplog.at_level(logging.DEBUG):
        claude_of(client_of(build_app()))
    assert "someone@example.com" not in caplog.text


def test_no_claude_installed_is_left_as_they_say() -> None:
    claude = claude_of(client_of(build_app()))
    assert claude["installed"] is False


def test_their_page_gains_our_three_scripts_and_nothing_else() -> None:
    res = client_of(build_app()).get("/?view=workspace/sub-ws-dash")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    around = TAGS + b"\n" + THEIR_TAG + b"\n" + AFTER_TAG
    assert res.content.count(around) == 1
    assert res.content.replace(around, THEIR_TAG) == INDEX


def test_a_page_without_the_marker_is_unchanged_and_logged_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    page = b"<!doctype html><title>renamed</title><script src='./main.js'></script>\n"
    (tmp_path / "static").mkdir()
    (tmp_path / "static" / "index.html").write_bytes(page)
    monkeypatch.setattr(server, "_STATIC", tmp_path / "static")
    client = client_of(build_app())
    with caplog.at_level(logging.WARNING):
        assert client.get("/?view=chart").content == page
        assert client.get("/?win=2").content == page
    assert len([r for r in caplog.records if "app.js" in r.getMessage()]) == 1


@pytest.mark.parametrize("name", ["assistant.js", "ui.js", "after.js"])
def test_our_scripts_are_served(name: str) -> None:
    res = client_of(build_app()).get(f"/api/alpha/{name}")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/javascript")
    assert res.content == (UI_FOLDER / name).read_bytes()
