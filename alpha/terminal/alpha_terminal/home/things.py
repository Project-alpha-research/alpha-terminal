"""The "things to know" codes: what changed in each market at its last completed bar.

Why it is built this way: the Home widget must say in short sentences what moved, without a model
writing them. So Python only computes one number per market per day, whose bits are the changes
(`THING_SENTENCES` names each bit), and the widget turns each bit into its fixed sentence. A bit
reads the market's own previous bar (`Panel.series`), never the row before in the union index, so a
stock is not compared with a crypto weekend row. A code is NaN where the market has no bar, and 0
where it has one and no bit is on.

The gap bits only exist for classes in `WEEKDAY_CLASSES`: a crypto daily bar opens where the last
one closed, so a gap there means nothing. A stock's daily bar is a UTC day with extended hours, so
this gap is not the regular-session gap; it is the move between two UTC-day closes and opens.

Every value at bar t uses only bars up to t (a shift and a trailing window that leaves t out), so a
later bar never moves an earlier code.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from alpha_terminal.markets.bars import Panel
from alpha_terminal.markets.universe import WEEKDAY_CLASSES

# The table names as the owner reads them in My Data.
TITLES = {"alpha_things": "Home: things to know"}
CRASH_ON = 1
CRASH_NEW = 2
VOL_UP = 4
VOL_DOWN = 8
GAP_UP = 16
GAP_DOWN = 32
TREND_UP = 64
TREND_DOWN = 128
GAP_MULTIPLE = 1.0
RANGE_BARS = 20
THING_SENTENCES: dict[int, str] = {
    CRASH_ON: (
        "{symbol}: crash flag on. Its 24-month return is below zero and its volatility over three "
        "months is in the top fifth of its last three years."
    ),
    CRASH_NEW: "{symbol}: the crash flag turned on at this bar.",
    VOL_UP: "{symbol}: volatility state went up.",
    VOL_DOWN: "{symbol}: volatility state went down.",
    GAP_UP: "{symbol}: opened above the last close by more than one average day's range.",
    GAP_DOWN: "{symbol}: opened below the last close by more than one average day's range.",
    TREND_UP: "{symbol}: the combined trend forecast turned up.",
    TREND_DOWN: "{symbol}: the combined trend forecast turned down.",
}


def _own(done: Mapping[str, pd.DataFrame], name: str, symbol: str, index: pd.Index) -> pd.Series:
    """The earlier reading on the market's own bars; all NaN when that reading is not there."""
    table = done.get(name)
    if table is None or symbol not in table.columns:
        return pd.Series(float("nan"), index=index)
    return table[symbol].reindex(index)


def _gap_bits(panel: Panel, symbol: str, own: pd.Index) -> pd.Series:
    close = panel.series("close", symbol)
    day_range = (panel.high[symbol].reindex(own) - panel.low[symbol].reindex(own)) / close
    # Shifted so the average holds only the bars before t, never t itself.
    average = day_range.shift(1).rolling(RANGE_BARS, min_periods=RANGE_BARS).mean()
    move = panel.open[symbol].reindex(own) / close.shift(1) - 1
    limit = GAP_MULTIPLE * average
    return (move > limit) * GAP_UP + (-move > limit) * GAP_DOWN


def _market_codes(panel: Panel, done: Mapping[str, pd.DataFrame], symbol: str) -> pd.Series:
    own = panel.series("close", symbol).index
    crash = _own(done, "alpha_crash", symbol, own)
    vol = _own(done, "alpha_vol_state", symbol, own)
    trend = _own(done, "alpha_trend", symbol, own)
    before_crash, before_vol, before_trend = crash.shift(1), vol.shift(1), trend.shift(1)
    code = (
        (crash == 1) * CRASH_ON
        + ((crash == 1) & (before_crash == 0)) * CRASH_NEW
        + (vol > before_vol) * VOL_UP
        + (vol < before_vol) * VOL_DOWN
        + ((trend > 0) & (before_trend < 0)) * TREND_UP
        + ((trend < 0) & (before_trend > 0)) * TREND_DOWN
    )
    if panel.classes[symbol] in WEEKDAY_CLASSES:
        code = code + _gap_bits(panel, symbol, own)
    return code.astype(float)


def things_codes(panel: Panel, done: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """One code per market per bar; the bits are the constants above."""
    index = panel.close.index
    codes = {
        symbol: _market_codes(panel, done, symbol).reindex(index) for symbol in panel.close.columns
    }
    return pd.DataFrame(codes, index=index, columns=panel.close.columns)


def things_tables(panel: Panel, done: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {"alpha_things": things_codes(panel, done)}
