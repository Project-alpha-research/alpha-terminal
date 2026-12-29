"""The trend records through the engine and through `run_idea`, on made-up bars.

`test_library_trend.py` holds the trades worked out by hand; here the whole way is walked: the
engine's own look-ahead check, the money in the market, and the setting that names a rival.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import sweep as sweep_module
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.home.trend import combined_forecast
from alpha_terminal.ideas import steps
from alpha_terminal.ideas.find import find_ideas, run_idea
from alpha_terminal.ideas.library import find_record

BARS = 2600
WITH_CODE = {
    "bitcoin-averages",
    "coin-nine-breakouts",
    "dual-momentum",
    "forecast-ladder",
    "forecast-ladder-change",
    "forecast-one-speed",
    "industry-breakout",
    "moving-average-trend",
    "tactical-trend-10-month",
    "ten-year-high-breakout",
    "time-series-momentum",
    "trend-three-speeds",
    "volatility-timing",
}


@pytest.fixture(autouse=True)
def _state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def made_up(seed: int, freq: str = "B") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, BARS)))
    open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.003, BARS))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.004, BARS)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.004, BARS)))
    days = pd.date_range("2015-01-01", periods=BARS, freq=freq)
    prices = {"open": open_, "high": high, "low": low, "close": close}
    return pd.DataFrame({"ts": days.as_unit("s").asi8, **prices, "volume": 1000.0})


def test_thirteen_trend_records_have_code_and_the_200_bar_average_is_there_once() -> None:
    listed = re.findall(
        r"^([a-z0-9-]+) \| ", find_ideas("trend", with_code=True, limit=50), re.MULTILINE
    )
    of_family = [name for name in listed if find_record(name).run.family == "trend"]
    assert set(of_family) >= WITH_CODE
    average = [name for name in of_family if "200-bar average" in find_record(name).run.rule]
    assert average == ["moving-average-trend"]


@pytest.mark.parametrize(
    ("name", "symbol", "freq"),
    [("forecast-ladder", "AAA", "B"), ("coin-nine-breakouts", "BTC/USD", "D")],
)
def test_a_ladder_reads_no_later_bar_and_borrows_nothing(name: str, symbol: str, freq: str) -> None:
    stats = AlphaEngine().run(find_record(name).run.code, made_up(4, freq), symbol, "1d").stats
    assert stats["totalTrades"] > 20
    assert stats["alphaLookaheadChecked"] > 0
    assert (stats["alphaLookaheadFlags"], stats["alphaLookaheadErrors"]) == (0, 0)
    assert 0 < stats["alphaGrossLeverageMax"] <= 1.02


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """A terminal whose backtest route runs the real engine on made-up bars."""
    sent: list[dict] = []

    def post(path: str, body: dict, *, timeout: float | None = None) -> dict:
        assert path == "/api/backtest"
        sent.append(body)
        result = AlphaEngine().run(
            body["script"], made_up(5), body["symbol"], "1d", dict(body["options"])
        )
        return {"stats": result.stats}

    fake = SimpleNamespace(post=post, close=lambda: None)
    monkeypatch.setattr(sweep_module, "TerminalApi", lambda url: fake)
    monkeypatch.setattr(sweep_module, "Pacer", lambda: SimpleNamespace(wait=lambda: None))
    return sent


def test_the_rival_of_dual_momentum_reaches_the_script(
    terminal: list[dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[str] = []

    def stored(symbol: str) -> pd.DataFrame:
        read.append(symbol)
        return made_up(6)

    monkeypatch.setattr(steps, "stored_bars", stored)
    text = run_idea("dual-momentum", symbol="EFA", params={"rival": "SPY"})
    assert "Our version, not the author's exact system." in text
    (sent,) = terminal
    assert (sent["symbol"], sent["options"]["params"]) == ("EFA", {"rival": "SPY"})
    assert set(read) == {"SPY"}
    (row,) = read_rows()
    assert (row["market"], row["variants"]) == ("EFA|1d", 1)


def test_a_coin_idea_shows_holding_the_same_coin(terminal: list[dict]) -> None:
    text = run_idea("bitcoin-averages")
    kept = {row["market"]: row["readings"] for row in read_rows()}
    for symbol in ("BTC/USD", "ETH/USD"):
        (line,) = [line for line in text.splitlines() if line.startswith(f"{symbol} | ")]
        cells, readings = line.split(" | "), kept[f"{symbol}|1d"]
        assert cells[2] == f"{readings['alphaHoldReturnPerYearPct']:.1f}"
        assert cells[6] == f"{readings['alphaHoldMaxDrawdownPct']:.1f}"


# --- rules with a stop, and the ladder with its change, worked out by hand ---------------------


def script(name: str, closes: np.ndarray, reach: float = 0.0) -> tuple[pd.DataFrame, list[dict]]:
    """The bars, each `reach` above and below its close, and what the record trades on them."""
    days = pd.date_range("2015-01-01", periods=len(closes), freq="D").as_unit("s").asi8
    df = pd.DataFrame({"ts": days, "open": closes, "high": closes + reach, "low": closes - reach})
    df = df.assign(close=closes, volume=1.0)
    space = {"df": df.copy(), "params": {}}
    exec(find_record(name).run.code, space)
    return df, space["trades"]


def test_a_ten_year_high_and_its_stop() -> None:
    # The first close, 200, is the high until bar 300 closes at 201; a year of closes is no high.
    # Each bar moves 2, so once the jump has left the 42 bars the stop is 201 - 10 x 2 = 181.
    closes = np.r_[200.0, np.full(299, 100.0), np.full(50, 201.0), 182.0, np.full(5, 180.5)]
    _, trades = script("ten-year-high-breakout", closes, reach=1.0)
    assert trades == [{"entry_i": 301, "exit_i": 352}]


def test_a_breakout_of_the_lower_band_and_the_low_of_40_bars() -> None:
    # A price that falls 1 a bar has its 20-bar average 9.5 above it and a mean move of 1, so the
    # upper band is 9.5 + 2.8 = 12.3 above; the highest close of 20 bars is 19 above.
    fall = 500.0 - np.arange(400)
    last = fall[-1]
    _, none = script("industry-breakout", np.r_[fall, last + 12.0, np.full(5, last)])
    assert none == []
    # In after bar 400. Bars 401 to 440 close at one price, so at bar 440 the lowest of 40 closes
    # is the price itself. Bar 441 closes at that stop, and the fund is sold at the next open.
    closes = np.r_[fall, last + 12.5, np.full(41, last + 100.0), last, last]
    _, trades = script("industry-breakout", closes)
    assert trades == [{"entry_i": 401, "exit_i": 442}]


def test_nine_breakouts_share_one_stop_and_shrink_with_the_risk() -> None:
    closes = np.r_[np.tile([102.0, 100.0], 200), 110.0, 106.0, 106.0, 104.9, 104.9, 104.9]
    _, trades = script("coin-nine-breakouts", closes)

    def held(bar: int) -> int:
        return sum(t["entry_i"] <= bar < t["exit_i"] for t in trades)

    # Bar 400 is a new high for all nine; the share is 25% over the yearly spread of 90 moves.
    moves = closes[311:401] / closes[310:400] - 1
    share = 0.25 / (np.std(moves, ddof=1) * np.sqrt(365))
    assert 0.55 < share < 0.6
    assert held(401) == 5
    # The stop of all nine is the middle of 110 and 100: 106 is over it and 104.9 is not.
    assert held(403) > 0
    assert held(404) == 0


def test_the_ladder_with_its_change_counts_the_last_ten_bars() -> None:
    df, trades = script("forecast-ladder-change", made_up(8)["close"].to_numpy())
    level = combined_forecast(df["close"])
    plain = [now + (now - before) for now, before in zip(level[10:], level[:-10], strict=True)]
    assert trades == steps.step_trades(df, np.r_[np.full(10, np.nan), plain] / 10)
    assert trades
