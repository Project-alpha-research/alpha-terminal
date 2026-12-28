"""Chart setups of the idea library, each with one fixed written definition.

Why it is built this way: a trader's setup has as many readings as traders. Each function here is
one reading, with its numbers in the open, so that a result belongs to exactly these words. Bar
geometry (true range, swings, order blocks, directional index) comes from `alpha_patterns`. Every
answer at bar t uses bars up to the close of t alone: a swing counts from the bar that confirmed it.

Each setup function gives one True or False per bar of `df` (ts, open, high, low, close, volume).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_patterns import OHLCV, find_swings
from alpha_patterns.context import find_order_blocks
from alpha_patterns.oscillators import directional_index
from alpha_patterns.series import atr


def bars_of(df: pd.DataFrame) -> OHLCV:
    """The container of `alpha_patterns`; high and low are widened to hold open and close."""
    p = {name: df[name].to_numpy(float) for name in ("open", "high", "low", "close")}
    return OHLCV(
        ts=df["ts"].to_numpy(float) * 1000.0,
        open=p["open"],
        high=np.maximum.reduce([p["high"], p["open"], p["close"]]),
        low=np.minimum.reduce([p["low"], p["open"], p["close"]]),
        close=p["close"],
        volume=df["volume"].fillna(0.0).to_numpy(float),
    )


def usual_range(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """The mean true range of the last `window` bars, this bar included; empty before a full one."""
    if len(df) < 2:
        return pd.Series(np.nan, index=df.index)
    values = pd.Series(atr(bars_of(df), window), index=df.index)
    return values.where(np.arange(len(df)) >= window)


def trend_strength(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Wilder's ADX; empty for its first 3 windows, while its averages still settle."""
    if len(df) < 2:
        return pd.Series(np.nan, index=df.index)
    values = pd.Series(directional_index(bars_of(df), window=window).adx, index=df.index)
    return values.where(np.arange(len(df)) >= 3 * window)


def range_break(df: pd.DataFrame, side: str, bars: int = 40, flat: float = 8.0) -> pd.Series:
    """A poke out of a flat range that closes back inside it: "under" is a spring, "over" its twin.

    The range is the `bars` bars before this one. It is flat when its height is at most `flat`
    usual ranges, measured at the bar before.
    """
    top = df["high"].rolling(bars).max().shift(1)
    bottom = df["low"].rolling(bars).min().shift(1)
    is_flat = (top - bottom) <= flat * usual_range(df).shift(1)
    back = (df["close"] > bottom) & (df["close"] < top)
    poked = df["low"] < bottom if side == "under" else df["high"] > top
    return is_flat & back & poked


def three_push_low(df: pd.DataFrame, lookback: int = 3, within: int = 60) -> pd.Series:
    """Three swing lows, each lower, the second step down smaller than the first.

    True on the bar that confirms the third low, `lookback` bars after it.
    """
    found = np.zeros(len(df), dtype=bool)
    if len(df) >= 2 * lookback + 1:
        lows = find_swings(bars_of(df), lookback=lookback, kind="low")
        for one, two, three in zip(lows, lows[1:], lows[2:], strict=False):
            first, second = one.price - two.price, two.price - three.price
            if first > second > 0 and three.index - one.index <= within:
                found[three.confirmed_index] = True
    return pd.Series(found, index=df.index)


def order_block_return(df: pd.DataFrame, within: int = 60) -> pd.Series:
    """The first return into a bullish order block that closes above the block's lower edge.

    Two strong candles may have the same last falling candle: that is one block, with one return.
    """
    found, seen = np.zeros(len(df), dtype=bool), set()
    if len(df) >= 2:
        close = df["close"].to_numpy(float)
        for block in find_order_blocks(bars_of(df)):
            if block.direction != "bullish" or block.index in seen:
                continue
            seen.add(block.index)
            at = block.mitigated_index
            if 0 <= at <= block.index + within:
                found[at] |= bool(close[at] > block.bottom)
    return pd.Series(found, index=df.index)


def average_since_low(df: pd.DataFrame, window: int = 250) -> pd.DataFrame:
    """The volume-weighted average price since the lowest low of the last `window` bars.

    Columns `average` and `age` (bars since that low). Without volume every bar weighs the same.
    """
    low = df["low"].to_numpy(float)
    volume = df["volume"].fillna(0.0).to_numpy(float)
    typical = (df["high"] + df["low"] + df["close"]).to_numpy(float) / 3
    paid = np.r_[0.0, np.cumsum(typical * volume)]
    traded = np.r_[0.0, np.cumsum(volume)]
    average, age = np.full(len(df), np.nan), np.full(len(df), -1)
    for i in range(window - 1, len(df)):
        start = i - window + 1
        at = start + int(np.argmin(low[start : i + 1]))
        size = traded[i + 1] - traded[at]
        age[i] = i - at
        average[i] = (paid[i + 1] - paid[at]) / size if size > 0 else typical[at : i + 1].mean()
    return pd.DataFrame({"average": average, "age": age}, index=df.index)


def steps_up(df: pd.DataFrame, size: float = 2.0) -> pd.Series:
    """A bar whose close is `size` usual ranges above the last mark; a fall that far resets it."""
    close, usual = df["close"].to_numpy(float), usual_range(df).to_numpy()
    found, mark = np.zeros(len(df), dtype=bool), None
    for i in range(len(df)):
        if not np.isfinite(usual[i]):
            continue
        if mark is None:
            mark = close[i]
        elif abs(close[i] - mark) >= size * usual[i]:
            found[i] = close[i] > mark
            mark = close[i]
    return pd.Series(found, index=df.index)


def high_tight_flag(
    df: pd.DataFrame, rise: float = 0.9, pole: int = 40, fall: float = 0.25
) -> pd.Series:
    """A rise of `rise` or more within `pole` bars, a rest of 10 to 24 bars, then a new high close.

    The rest starts after the bar with the highest high and never falls more than `fall` under it.
    """
    high, low = df["high"].to_numpy(float), df["low"].to_numpy(float)
    close = df["close"].to_numpy(float)
    found = np.zeros(len(df), dtype=bool)
    for i in range(pole + 25, len(df)):
        window = high[i - 25 : i]
        top = i - 25 + int(np.argmax(window))
        if i - 1 - top < 10 or close[i] <= high[top]:
            continue
        start = low[top - pole : top + 1].min()
        rest = low[top + 1 : i].min()
        found[i] = high[top] >= (1 + rise) * start and rest >= (1 - fall) * high[top]
    return pd.Series(found, index=df.index)


def trend_template(df: pd.DataFrame) -> pd.Series:
    """The price conditions of a stage 2 up-trend, all true at once.

    The close is over its 50-bar mean, that over the 150-bar mean, and that over the 200-bar mean,
    which is higher than 21 bars ago. The close is at least 30% over the lowest low of 252 bars and
    at most 25% under their highest high.
    """
    close = df["close"]
    a50, a150, a200 = (close.rolling(n).mean() for n in (50, 150, 200))
    low, high = df["low"].rolling(252).min(), df["high"].rolling(252).max()
    order = (close > a50) & (a50 > a150) & (a150 > a200)
    return order & (a200 > a200.shift(21)) & (close >= 1.3 * low) & (close >= 0.75 * high)
