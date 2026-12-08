"""The alpha-terminal launcher, tested over HTTP and through `main`, never through its parts."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import alpha_terminal
import lse_terminal
import pytest
import uvicorn
from alpha_terminal.cli import main
from alpha_terminal.launcher import build_app
from fastapi.testclient import TestClient

ALPHA = Path(__file__).resolve().parents[1]
INDEX = (Path(lse_terminal.__file__).parent / "ui" / "static" / "index.html").read_bytes()
BROKEN = "lse_terminal.engines: alpha-broken: boom"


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
def serve_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def run(app, **kwargs) -> None:
        calls.append({"app": app, **kwargs})

    monkeypatch.setattr(uvicorn, "run", run)
    return calls


def test_health_reports_both_versions(client: TestClient) -> None:
    res = client.get("/api/alpha/health")
    assert res.status_code == 200
    assert res.json() == {
        "alpha_terminal": alpha_terminal.__version__,
        "upstream_base": (ALPHA / "UPSTREAM_BASE").read_text().strip(),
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
    assert res.content == INDEX


def test_their_static_files_still_pass(client: TestClient) -> None:
    assert client.get("/app.js").status_code == 200


def test_a_failed_plugin_stops_the_build(broken_plugin: None) -> None:
    with pytest.raises(RuntimeError) as err:
        build_app()
    assert "a plug-in failed to load" in str(err.value)
    assert "alpha-broken: boom" in str(err.value)


def test_main_serves_the_app_on_their_defaults(serve_calls: list[dict]) -> None:
    assert main(["--no-browser"]) == 0
    assert len(serve_calls) == 1
    assert serve_calls[0]["host"] == "127.0.0.1"
    assert serve_calls[0]["port"] == 7787
    assert "/api/alpha/health" in [getattr(r, "path", None) for r in serve_calls[0]["app"].routes]


def test_main_reports_a_failed_plugin_and_does_not_serve(
    broken_plugin: None, serve_calls: list[dict], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--no-browser"]) == 1
    assert serve_calls == []
    assert "a plug-in failed to load" in capsys.readouterr().err
