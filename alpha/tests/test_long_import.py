"""A long history from files on this computer goes into My Data and a backtest runs on it.

Seam: `import_long` and the built app over HTTP. Every price here is made up.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.launcher import build_app
from alpha_terminal.long_import import import_long
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from lse_terminal.providers import userdata

DAYS = pd.bdate_range("1993-02-01", periods=60, tz="UTC")
FIRST, LAST = 728524800, 735523200  # 1993-02-01 and 1993-04-23
ONE_TRADE = 'trades = [{"entry_i": 2, "exit_i": 5}]'
USE = (
    "Use AAA_LONG in a backtest. Dividends are left out there. "
    "The names here still trade today, so names that failed are missing (survivors only)."
)


@pytest.fixture(autouse=True)
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """AAA rises a little each day and has a 3-for-1 split, so its prices have long decimals."""
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "files"))
    root = tmp_path / "files" / "main" / "store"
    for part in ("bars", "actions"):
        (root / part).mkdir(parents=True)
    split = {"action_type": "split", "ex_date": "1993-03-01", "ratio": 3.0, "amount": None}
    (root / "actions" / "AAA.json").write_text(json.dumps([split]))
    price = np.where(np.arange(60) < 20, 300.0, 100.0) + np.arange(60) * 0.25
    frame = pd.DataFrame({"ts": DAYS, "open": price, "high": price + 1, "low": price - 1})
    frame.assign(close=price + 0.5, volume=900.0).to_parquet(root / "bars" / "AAA.parquet")
    return root


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


def answering(handler) -> TerminalApi:
    transport = httpx.MockTransport(handler)
    return TerminalApi(client=httpx.Client(transport=transport, base_url="http://127.0.0.1"))


def backtest(client: TestClient, symbol: str, script: str = ONE_TRADE) -> dict:
    body = {"provider": "userdata", "symbol": symbol, "timeframe": "1d", "script": script}
    answer = client.post("/api/backtest", json=body)
    assert answer.status_code == 200, answer.text
    return answer.json()["stats"]


def test_the_import_gives_one_whole_dataset(client: TestClient) -> None:
    text = import_long("aaa", TerminalApi(client=client))
    assert "AAA, 60 daily bars from 1993-02-01 to 1993-04-23" in text
    assert text.endswith(USE)
    assert "The terminal kept" not in text
    entry = userdata.load_manifest()["AAA_LONG"]
    assert (entry["rows"], entry["first_ts"], entry["last_ts"]) == (60, FIRST, LAST)
    assert (entry["folder"], entry["kind"]) == ("ALPHA long history", "ohlcv")
    assert entry["name"] == "AAA since 1993 (files on this computer)"
    kept = pd.read_csv(userdata.dataset_path("AAA_LONG"))
    assert list(kept.columns) == ["ts", "open", "high", "low", "close", "volume"]
    # Before the split: a third of 300.50, and three times the shares.
    assert kept["close"].iloc[0] == pytest.approx(100.1666667, rel=1e-6)
    assert kept["volume"].iloc[[0, -1]].tolist() == [2700.0, 900.0]


def test_a_second_import_replaces_the_first(client: TestClient) -> None:
    api = TerminalApi(client=client)
    first = import_long("AAA", api)
    assert import_long("AAA_LONG", api) == first
    assert [name for name in userdata.load_manifest() if name.startswith("AAA")] == ["AAA_LONG"]


def test_a_backtest_on_the_long_file_counts_with_its_market(client: TestClient) -> None:
    import_long("AAA", TerminalApi(client=client))
    userdata.import_csv("AAA", userdata.dataset_path("AAA_LONG").read_text())
    assert backtest(client, "AAA")["alphaTrialCount"] == 1
    # Another script: the same script on the same bars is the same try.
    stats = backtest(client, "AAA_LONG", ONE_TRADE.replace("5", "9"))
    assert stats["alphaDataSource"].startswith("My Data file 'AAA_LONG'")
    assert (stats["alphaBarCount"], stats["alphaBarsFrom"][:10]) == (60, "1993-02-01")
    assert stats["alphaTrialCount"] == 2
    row = read_rows()[-1]
    assert (row["market"], row["symbol"]) == ("AAA|1d", "AAA_LONG")
    backtest(client, "AAA_LONG", "# run: AAA_LONG 1d\n" + ONE_TRADE)
    assert read_rows()[-1]["market"] == "AAA|1d"


def test_an_import_writes_no_ledger_row(client: TestClient) -> None:
    import_long("AAA", TerminalApi(client=client))
    assert read_rows() == []


@pytest.mark.parametrize(
    "changed", [{"rows": 59}, {"first_ts": FIRST + 86400}, {"last_ts": LAST - 86400}]
)
def test_a_difference_in_what_the_terminal_kept_is_said(changed: dict) -> None:
    kept = {"rows": 60, "first_ts": FIRST, "last_ts": LAST, **changed}
    text = import_long("AAA", answering(lambda _request: httpx.Response(200, json=kept)))
    assert "The terminal kept" in text
    assert "60 rows from 1993-02-01 to 1993-04-23 were sent" in text


def test_no_name_gives_the_list_and_a_wrong_name_one_sentence_with_it() -> None:
    def never(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"asked {request.url}")

    assert import_long("", answering(never)) == "Long histories on this computer: AAA."
    assert import_long("BBB", answering(never)) == (
        "No long history of BBB on this computer. Names here: AAA."
    )


def test_a_terminal_that_does_not_answer_is_a_plain_sentence() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    text = import_long("AAA", answering(down))
    assert text.startswith("ALPHA Terminal does not answer at http://127.0.0.1.")
    assert USE not in text


def test_the_panel_lists_the_import_with_a_prompt_that_names_it() -> None:
    call = "alpha_terminal.long_import:import_long"
    (tool,) = [t for t in load_tools() if t.call == call]
    assert tool.group == "Test it"
    assert tool.prompt.startswith("Test this on SPY since 1993")
    assert "import_long from alpha_terminal.long_import" in tool.prompt
