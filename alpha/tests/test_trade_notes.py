"""The notes beside the trade pictures, against figures worked out by hand on planted bars.

The bars stand at 100 but for the days on which a trade is made to move, so the worst point, the
best point and the result of each trade can be read off the plan below.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.anatomy import excursions
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.recorded import load_run
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports.pictures import show_result
from alpha_terminal.terminal_api import TerminalApi

DAY = 86400
# In at the open of a bar at 100, out at the open of a later bar: in, out, low, high, exit price.
PLAN = (
    (2, 6, 95, 125, 110),  # +10%, gave back 15
    (10, 14, 98, 104, 102),  # +2%
    (24, 28, 90, 103, 92),  # -8%
    (32, 42, 97, 120, 99),  # -1%, gave back 21
)


@pytest.fixture(autouse=True)
def own_state(state) -> None:
    """The run ledger and the page index of each test are its own."""


def flat(count: int) -> pd.DataFrame:
    """Daily bars at 100 from Monday 2017-01-02 on."""
    first = int(pd.Timestamp("2017-01-02", tz="UTC").timestamp())
    prices = dict.fromkeys(("open", "high", "low", "close"), 100.0)
    return pd.DataFrame({"ts": first + np.arange(count) * DAY, **prices, "volume": 1e3})


def planned() -> pd.DataFrame:
    bars = flat(45)
    for first, last, low, high, out in PLAN:
        bars.loc[first + 1, "low"] = low
        bars.loc[first + 2, "high"] = high
        bars.loc[last, ["open", "high", "low"]] = [out, max(out, 100), min(out, 100)]
    return bars


def backtest(frame: pd.DataFrame, script: str) -> int:
    AlphaEngine().run(script, frame, "TEST", "1d", {"commission_pct": 0})
    return len(read_rows())


def test_the_notes_of_four_planned_trades(shown_run) -> None:
    spans = [{"entry_i": first, "exit_i": last} for first, last, *_ in PLAN]
    run = backtest(planned(), f"trades = {spans}")
    found = excursions(load_run(run).result["trades"], load_run(run).bars)
    for one, (_, _, low, high, _) in zip(found, PLAN, strict=True):
        assert (one.worst, one.best) == pytest.approx((low / 100 - 1, high / 100 - 1))
    shown = shown_run(run)
    assert sorted(shown.notes("Trades on the price")) == sorted(
        [
            "4 trades: 2 gained, 2 lost.",
            "Largest loss: -8.0% not after costs, 2017-01-26 to 2017-01-30.",
            "Largest gain: +10.0% not after costs, 2017-01-04 to 2017-01-08.",
            "Longest time without a trade: 10 days, 2017-01-16 to 2017-01-26.",
            "Longest held: 10 days, from 2017-02-03.",
        ]
    )
    # Of -5 and -2 a tenth lies below -4.7; of 3 and 20 a tenth lies above 18.3.
    assert sorted(shown.notes("Worst point against best point")) == sorted(
        [
            "4 trades: 2 gained, 2 lost.",
            "Largest loss: -8.00%, in on 2017-01-26.",
            "9 in 10 of the trades that gained never fell below -4.70%.",
            "9 in 10 of the trades that lost never rose above +18.30%.",
            "Gave back the most: +20.00% at its best point, -1.00% at the end.",
        ]
    )


def test_the_share_in_a_trade_counts_the_bars_of_the_window() -> None:
    """One trade from bar 150 to the open of bar 160: ten steps from one close to the next."""
    run = backtest(flat(320), 'trades = [{"entry_i": 150, "exit_i": 160}]')
    ts = load_run(run).bars["ts"]
    reading = show_result(run, api=TerminalApi("http://127.0.0.1:9"))
    held = {window["ts"]: window["held"] * 126 for window in reading.data["rolling"]}
    counted = [held[int(ts[bar])] for bar in (150, 151, 160, 276, 277, 286)]
    assert counted == pytest.approx([0, 1, 10, 10, 9, 0])


def test_the_share_of_windows_below_zero_and_the_ends(shown_run) -> None:
    """A market that falls in its first half and rises in its second."""
    steps = np.r_[np.full(200, -0.002), np.full(200, 0.004)]
    steps = steps + np.random.default_rng(4).normal(0, 0.003, 400)
    close = 100 * np.exp(np.cumsum(steps))
    open_ = np.r_[close[0], close[:-1]]
    bars = flat(400).assign(
        open=open_, close=close, high=np.maximum(open_, close), low=np.minimum(open_, close)
    )
    run = backtest(bars, 'trades = [{"entry_i": 0, "exit_i": len(df) - 1}]')
    moves = pd.Series(close).pct_change().dropna()
    moves.iloc[-1] = 0.0  # the trade leaves at the open of the last bar, the close before it
    windows = moves.rolling(126)
    sharpe = (windows.mean() / windows.std() * np.sqrt(load_run(run).per_year)).dropna()
    below = f"{(sharpe < 0).mean() * 100:.0f}%"
    assert below not in ("0%", "50%", "100%")
    notes = shown_run(run).notes("Sharpe of the last 126 bars")
    assert f"Share of windows below 0: {below}." in notes
    ends = {"Highest": sharpe.max(), "Lowest": sharpe.min(), "Newest": sharpe.iloc[-1]}
    for word, value in ends.items():
        assert any(note.startswith(f"{word}: {value:.2f}, the 126 bars to ") for note in notes)
