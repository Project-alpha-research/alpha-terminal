"""What a look at the owner's own file leaves behind: its ledger row names the file as its source.

One stand-in for the terminal gives the same bars for My Data and for LSE and writes down which of
the two was asked, so a row can differ in its source alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.clean import row_source
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.known_factors import known_factors
from alpha_terminal.research.character import character
from alpha_terminal.research.correlations import correlations
from alpha_terminal.setup_lab import event_days, load_bars, trade_setup, when_it_works
from alpha_terminal.setup_lab import load as load_module
from alpha_terminal.shapes.lookalike import lookalike

HOLD = 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]'
SOURCE = "My Data file 'RIVER', a local file and not LSE market data"

pytestmark = pytest.mark.usefixtures("state")


def walk(symbol: str) -> pd.DataFrame:
    """1,500 weekdays of a random walk from 100, its own for each name."""
    moves = np.random.default_rng(sum(symbol.encode())).normal(0.0002, 0.01, 1499)
    close = 100 * np.exp(np.r_[0.0, np.cumsum(moves)])
    days = pd.bdate_range("2019-01-01", periods=1500).as_unit("s").asi8
    prices = dict.fromkeys(("open", "high", "low", "close"), close)
    return pd.DataFrame({"ts": days, **prices, "volume": 1000.0})


class Terminal:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def get(self, path: str, params: dict | None = None, **_: object) -> dict | list:
        if path == "/api/candles":
            self.asked.append(params["provider"])
            return {"candles": walk(params["symbol"]).to_numpy().tolist()}
        if path == "/api/economic-calendar":
            fed = {"event": "Fed Interest Rate Decision", "region": "US"}
            return [fed | {"datetime": f"{year}-03-18T18:00:00Z"} for year in (2020, 2021, 2022)]
        return []


@pytest.fixture(autouse=True)
def terminal(monkeypatch: pytest.MonkeyPatch) -> Terminal:
    made = Terminal()
    monkeypatch.setattr(load_module, "TerminalApi", lambda: made)
    return made


def rises(df: pd.DataFrame) -> pd.Series:
    return df.close > df.close.shift(1)


LOOKS = {
    "trade_setup": lambda _, **m: trade_setup(load_bars("RIVER", **m), rises, symbol="RIVER"),
    "when_it_works": lambda _, **m: when_it_works(load_bars("RIVER", **m), rises, symbol="RIVER"),
    "event_days": lambda api, **m: event_days("RIVER", "fed", api=api, **m),
    "lookalike": lambda _, **m: lookalike("RIVER", **m),
    "character": lambda _, **m: character("RIVER", **m),
    "correlations": lambda _, **m: correlations(["RIVER", "SPY"], **m),
}


@pytest.mark.parametrize("name", LOOKS)
def test_the_row_of_a_look_at_a_file_says_its_source(terminal: Terminal, name: str) -> None:
    LOOKS[name](terminal, my_data="RIVER")
    LOOKS[name](terminal)
    own, other = read_rows()
    assert own["data_source"] == row_source(own) == SOURCE
    assert "data_source" not in other and row_source(other) == ""
    assert "bars_note" not in own and "bars_note" not in other


def test_an_older_row_says_its_source_in_its_notes_alone() -> None:
    notes = ["Too few matches.", f"Data: {SOURCE}. Dropped 1 unfinished bar."]
    assert row_source({"readings": {"notes": notes}}) == SOURCE
    assert row_source({"readings": {"alphaDataSource": "LSE market data", "notes": []}}) == (
        "LSE market data"
    )


@pytest.mark.parametrize("on_file", [True, False])
def test_a_run_that_holds_spy_is_all_market_beside_the_file_of_spy(
    terminal: Terminal, on_file: bool
) -> None:
    source = {"alpha_data_source": SOURCE.replace("RIVER", "SPY")} if on_file else {}
    AlphaEngine().run(HOLD, walk("SPY"), "SPY", "1d", source)
    found = known_factors(1, sector="", my_data=True)
    (part,) = found.data["day"]["parts"]
    assert part["slope"] == pytest.approx(1.0, abs=0.005)
    assert "1.00 (" in found.text and "Momentum basket: left out" in found.text
    assert "The parts are read from My Data files. Data: My Data file 'SPY'" in found.text
    other_hours = (
        "The run is not on a My Data file; other hours in those files would move the slopes."
    )
    assert (other_hours in found.text) != on_file
    assert set(terminal.asked) == {"userdata"}
    assert read_rows()[-1]["options"]["my_data"] is True
