"""The alpha-terminal launcher, tested over HTTP and through `main`, never through its parts."""

from __future__ import annotations

import logging
import signal
import subprocess
import sys
import urllib.request
from pathlib import Path

import alpha_terminal
import alpha_terminal.engine
import lse_terminal
import pytest
import uvicorn
from alpha_terminal.cli import main
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.tables import TableError
from fastapi.testclient import TestClient

ALPHA = Path(__file__).resolve().parents[1]
INDEX = (Path(lse_terminal.__file__).parent / "ui" / "static" / "index.html").read_bytes()
BROKEN = "lse_terminal.engines: alpha-broken: boom"
THEIRS = "LSE's own (lse_terminal.backtest.runner.PythonRunner)"


@pytest.fixture(autouse=True)
def _own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("BRUE_CONNECT_HOME", str(tmp_path / "brue-connect"))
    monkeypatch.delenv("LSE_API_KEY", raising=False)
    monkeypatch.delenv("ALPHA_TERMINAL_HOME_VIEW", raising=False)
    # `main` appends the user-packages folder to sys.path; give each test its own copy.
    monkeypatch.setattr(sys, "path", list(sys.path))


@pytest.fixture()
def client() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


@pytest.fixture()
def broken_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    def load_plugins(reg) -> None:
        reg.plugin_errors.append(BROKEN)

    monkeypatch.setattr("lse_terminal.engine.server.load_plugins", load_plugins)


@pytest.fixture()
def no_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    # The state after a checkout where `uv sync --project alpha` did not run.
    monkeypatch.setattr("lse_terminal.engine.server.load_plugins", lambda reg: None)


@pytest.fixture()
def serve_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def run(app, **kwargs) -> None:
        calls.append({"app": app, **kwargs})

    monkeypatch.setattr(uvicorn, "run", run)
    return calls


def test_health_reports_both_versions_and_the_honest_engine(client: TestClient) -> None:
    res = client.get("/api/alpha/health")
    assert res.status_code == 200
    assert res.json() == {
        "alpha_terminal": alpha_terminal.__version__,
        "upstream_base": (ALPHA / "UPSTREAM_BASE").read_text().strip(),
        "engine_ours": True,
        "engine": "ALPHA honest",
        "engine_version": alpha_terminal.engine.ENGINE_VERSION,
        "engine_message": "",
        "plugin_errors": [],
    }


def test_their_guard_covers_our_route(client: TestClient) -> None:
    res = client.get("/api/alpha/health", headers={"Host": "evil.example"})
    assert res.status_code == 403


def test_update_status_never_asks_the_network(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple] = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: asked.append((a, k)))
    res = client.get("/api/update/status")
    assert res.status_code == 200
    assert res.json() == {
        "current": lse_terminal.__version__,
        "latest": "",
        "update": False,
        "download": "",
    }
    assert asked == []


def test_root_redirects_to_the_home_view(client: TestClient) -> None:
    res = client.get("/", follow_redirects=False)
    assert res.status_code == 307
    assert res.headers["location"] == "/?view=workspace/sub-ws-dash"


def test_root_redirects_to_the_view_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_HOME_VIEW", "markets")
    client = TestClient(build_app(), base_url="http://127.0.0.1")
    res = client.get("/", follow_redirects=False)
    assert res.status_code == 307
    assert res.headers["location"] == "/?view=markets"


@pytest.mark.parametrize("query", ["win=w1", "view=markets"])
def test_root_with_a_view_or_window_is_their_page(client: TestClient, query: str) -> None:
    res = client.get(f"/?{query}", follow_redirects=False)
    assert res.status_code == 200
    ours = b"".join(
        b'<script src="/api/alpha/%s"></script>\n' % name for name in (b"assistant.js", b"ui.js")
    )
    theirs = b'<script src="./app.js"></script>'
    after = b'\n<script src="/api/alpha/after.js"></script>'
    assert res.content == INDEX.replace(theirs, ours + theirs + after)


def test_their_static_files_still_pass(client: TestClient) -> None:
    assert client.get("/app.js").status_code == 200


def test_a_failed_plugin_does_not_stop_the_build(broken_plugin: None) -> None:
    client = TestClient(build_app(), base_url="http://127.0.0.1")
    health = client.get("/api/alpha/health").json()
    assert health["plugin_errors"] == [BROKEN]
    assert "Honest engine is OFF" in health["engine_message"]
    assert "1 plug-in(s) failed to load" in health["engine_message"]


def test_a_missing_engine_entry_point_is_said_in_health(no_plugins: None) -> None:
    client = TestClient(build_app(), base_url="http://127.0.0.1")
    health = client.get("/api/alpha/health").json()
    assert health["engine_ours"] is False
    assert health["engine"] == THEIRS
    assert health["engine_version"] == 0
    assert (
        "LSE's own engine is active (found lse_terminal.backtest.runner.PythonRunner)"
        in (health["engine_message"])
    )


def test_main_serves_the_app_on_their_defaults(serve_calls: list[dict]) -> None:
    assert main(["--no-browser"]) == 0
    assert len(serve_calls) == 1
    assert serve_calls[0]["host"] == "127.0.0.1"
    assert serve_calls[0]["port"] == 7787
    assert "/api/alpha/health" in [getattr(r, "path", None) for r in serve_calls[0]["app"].routes]


def test_main_starts_and_says_so_when_a_plugin_failed(
    broken_plugin: None, serve_calls: list[dict], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--no-browser"]) == 0
    assert len(serve_calls) == 1
    err = capsys.readouterr().err
    assert "WARNING: Honest engine is OFF" in err
    assert "WARNING: plug-in failed to load: " + BROKEN in err
    assert "alpha-broken: boom" in err


def test_main_starts_and_says_so_when_our_engine_is_missing(
    no_plugins: None,
    serve_calls: list[dict],
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="alpha_terminal"):
        assert main(["--no-browser"]) == 0
    assert len(serve_calls) == 1
    err = capsys.readouterr().err
    assert "The numbers on the backtest screen are LSE's own" in err
    assert 'Run "uv sync --project alpha", then start again.' in err
    assert any("Honest engine is OFF" in r.getMessage() for r in caplog.records)


def test_main_starts_and_says_so_when_our_engine_cannot_be_imported(
    serve_calls: list[dict],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A None entry makes every import of the module fail, as an upstream rename would.
    monkeypatch.setitem(sys.modules, "alpha_terminal.engine.runner", None)
    assert main(["--no-browser"]) == 0
    assert len(serve_calls) == 1
    captured = capsys.readouterr()
    assert "WARNING: Honest engine is OFF" in captured.err
    assert "Honest engine: " not in captured.out


def test_main_does_not_say_all_is_well_when_only_a_plugin_failed(
    serve_calls: list[dict],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Our engine is active here (the broken plug-in is another one), yet the start is not well.
    real_load = lse_terminal.engine.server.load_plugins

    def load_ours_and_fail(reg) -> None:
        real_load(reg)
        reg.plugin_errors.append(BROKEN)

    monkeypatch.setattr("lse_terminal.engine.server.load_plugins", load_ours_and_fail)
    assert main(["--no-browser"]) == 0
    captured = capsys.readouterr()
    assert "WARNING: Honest engine is OFF" in captured.err
    assert "Honest engine: " not in captured.out


def _engine_row(app) -> dict:
    res = TestClient(app, base_url="http://127.0.0.1").get("/api/data/alpha_engine/rows")
    assert res.status_code == 200
    assert res.json()["nrows"] == 1
    return res.json()["rows"][0]


def test_main_says_all_is_well_and_writes_the_home_row(
    serve_calls: list[dict], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--no-browser"]) == 0
    out = capsys.readouterr()
    assert (
        f"Honest engine: ALPHA honest, version {alpha_terminal.engine.ENGINE_VERSION}." in out.out
    )
    assert "WARNING" not in out.err
    row = _engine_row(serve_calls[0]["app"])
    assert row["engine_ours"] == 1.0
    assert row["plugin_errors"] == 0.0


def test_main_writes_engine_ours_zero_when_our_engine_is_missing(
    no_plugins: None, serve_calls: list[dict]
) -> None:
    assert main(["--no-browser"]) == 0
    row = _engine_row(serve_calls[0]["app"])
    assert row["engine_ours"] == 0.0
    assert row["engine_version"] == 0.0


def test_main_goes_on_when_the_home_row_cannot_be_written(
    serve_calls: list[dict],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args, **kwargs):
        raise TableError("x")

    monkeypatch.setattr("alpha_terminal.cli.write_table", refuse)
    assert main(["--no-browser"]) == 0
    assert len(serve_calls) == 1
    assert "the Home status table could not be written" in capsys.readouterr().err


def test_main_goes_on_when_the_data_folder_cannot_be_written(
    serve_calls: list[dict], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # A real file-system refusal rises inside their import route as an OSError, not a TableError.
    data = tmp_path / "config" / "data"
    data.mkdir(parents=True)
    data.chmod(0o500)
    try:
        assert main(["--no-browser"]) == 0
    finally:
        data.chmod(0o700)
    assert len(serve_calls) == 1
    assert "the Home status table could not be written" in capsys.readouterr().err


# A process of its own, because a signal of the test run itself must stay as it is.
STARTED_WITH_NOHUP = """
import os, signal, subprocess, sys
from alpha_terminal.cli import let_children_hang_up

signal.signal(signal.SIGHUP, signal.SIG_IGN)
let_children_hang_up()
child = subprocess.Popen([sys.executable, "-c", "print(flush=True); input()"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
child.stdout.readline()
child.send_signal(signal.SIGHUP)
try:
    ended = child.wait(5)
except subprocess.TimeoutExpired:
    child.kill()
    ended = "the child did not end"
os.kill(os.getpid(), signal.SIGHUP)
print(ended)
"""


def test_a_terminal_started_with_nohup_outlives_a_hang_up_and_its_children_do_not() -> None:
    done = subprocess.run(
        [sys.executable, "-c", STARTED_WITH_NOHUP], capture_output=True, text=True, timeout=60
    )
    assert (done.returncode, done.stdout.strip()) == (0, str(-signal.SIGHUP.value)), done.stderr


def test_a_start_asks_for_it_and_a_hang_up_that_is_not_ignored_stays_as_it_is(
    serve_calls: list[dict],
) -> None:
    before = signal.getsignal(signal.SIGHUP)
    try:
        for own in (signal.SIG_DFL, lambda *_: None):
            signal.signal(signal.SIGHUP, own)
            assert main(["--no-browser"]) == 0
            assert signal.getsignal(signal.SIGHUP) == own
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        assert main(["--no-browser"]) == 0
        assert callable(signal.getsignal(signal.SIGHUP))
    finally:
        signal.signal(signal.SIGHUP, before)
