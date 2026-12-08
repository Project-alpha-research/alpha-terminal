"""`alpha-terminal scan`, tested over HTTP against the real terminal app in process."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest
from alpha_terminal import cli
from alpha_terminal.cli import main
from alpha_terminal.home import scan as scan_module
from alpha_terminal.home.scan import last_completed_day, scan
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

NOW = datetime(2026, 12, 8, 0, 30, tzinfo=UTC)


@pytest.fixture()
def http() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


@pytest.fixture()
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(path))
    return path


def test_the_last_completed_day_is_the_utc_day_before() -> None:
    assert last_completed_day(NOW) == pd.Timestamp("2026-12-07")
    assert last_completed_day(datetime(2026, 12, 8, 23, 59, tzinfo=UTC)) == pd.Timestamp(
        "2026-12-07"
    )
    with pytest.raises(ValueError, match="time zone"):
        last_completed_day(datetime(2026, 12, 8, 0, 30))


def test_a_scan_writes_the_markets_table(http: TestClient, state: Path) -> None:
    api = TerminalApi(client=http)
    report = scan(api, now=NOW, state=state)
    assert report.seed.action == "created"
    assert report.markets == 40
    receipt = report.tables["alpha_universe"]
    assert (receipt.rows, len(receipt.columns), receipt.last.isoformat()) == (
        1,
        40,
        "2026-12-07",
    )
    row = api.get("/api/data/alpha_universe/rows")["rows"][0]
    assert row["btc_usd"] == 3.0
    assert row["spy"] == 2.0


def test_a_second_scan_changes_nothing(http: TestClient, state: Path) -> None:
    api = TerminalApi(client=http)
    scan(api, now=NOW, state=state)
    again = scan(api, now=NOW, state=state)
    assert again.seed.action == "unchanged"
    assert api.get("/api/data/alpha_universe/rows")["nrows"] == 1


@pytest.fixture()
def in_process(http: TestClient, state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: TerminalApi(client=http))

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(scan_module, "datetime", Frozen)


def test_the_command_prints_what_it_read_and_wrote(
    in_process: None, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["scan"]) == 0
    out = capsys.readouterr().out
    assert "Read 40 markets." in out
    assert "Wrote alpha_universe: 1 rows, 40 columns, last UTC day 2026-12-07." in out


def test_the_command_says_plainly_when_the_terminal_does_not_answer(
    state: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(down), base_url="http://127.0.0.1")
    monkeypatch.setattr(cli, "TerminalApi", lambda *a, **k: TerminalApi(client=client))
    assert main(["scan"]) == 1
    err = capsys.readouterr().err
    assert "does not answer" in err
    assert "Traceback" not in err
