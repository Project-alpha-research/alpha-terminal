"""Common candle names, each with one fixed definition, and no more than that.

Why it is built this way: books draw candles, and programs differ on where "small" ends. The names
are those of Nison (Japanese Candlestick Charting Techniques, 1991), but for the plain inside and
outside bars; the limits are ours and stand here once. Size is measured against the mean range of
the 14 bars before the pattern, so a name means the same on a cheap coin and on a fund. The trend
that a reversal needs is the close against the close 5 bars before the pattern began.

Each entry gives one True or False per bar, from bars up to that bar's close.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

WARMUP = 25
TREND_BARS = 5
SMALL_BODY, LONG_BODY = 0.3, 0.6  # of the usual range


@dataclass(frozen=True)
class _Parts:
    open: pd.Series
    close: pd.Series
    body: pd.Series  # size of the body over the usual range
    size: pd.Series  # high to low over the usual range
    upper: pd.Series  # upper wick over the bar's own range
    lower: pd.Series  # lower wick over the bar's own range
    up: pd.Series
    down: pd.Series
    top: pd.Series  # upper edge of the body
    bottom: pd.Series  # lower edge of the body


def _parts(df: pd.DataFrame, bars: int) -> _Parts:
    span = df["high"] - df["low"]
    usual = span.rolling(14).mean().shift(bars)
    whole = span.where(span > 0)
    top, bottom = df[["open", "close"]].max(axis=1), df[["open", "close"]].min(axis=1)
    return _Parts(
        open=df["open"],
        close=df["close"],
        body=(top - bottom) / usual,
        size=span / usual,
        upper=(df["high"] - top) / whole,
        lower=(bottom - df["low"]) / whole,
        up=df["close"] > df["open"],
        down=df["close"] < df["open"],
        top=top,
        bottom=bottom,
    )


def _before(df: pd.DataFrame, bars: int, way: str) -> pd.Series:
    """The price fell (or rose) over the 5 bars before a pattern of `bars` bars."""
    move = df["close"].shift(bars) - df["close"].shift(bars + TREND_BARS)
    return move < 0 if way == "fall" else move > 0


def candles(df: pd.DataFrame) -> pd.DataFrame:
    """One column per name, True on the last bar of the pattern."""
    one, two, three = _parts(df, 1), _parts(df, 2), _parts(df, 3)
    fall1, rise1 = _before(df, 1, "fall"), _before(df, 1, "rise")
    fall2, rise2 = _before(df, 2, "fall"), _before(df, 2, "rise")
    fall3, rise3 = _before(df, 3, "fall"), _before(df, 3, "rise")
    small = one.body <= SMALL_BODY
    inside = (two.top <= two.top.shift(1)) & (two.bottom >= two.bottom.shift(1))
    around = (two.top >= two.top.shift(1)) & (two.bottom <= two.bottom.shift(1))
    long_before = two.body.shift(1) >= LONG_BODY
    middle_before = (two.open.shift(1) + two.close.shift(1)) / 2
    star = (three.body.shift(1) <= SMALL_BODY) & (three.body.shift(2) >= LONG_BODY)
    star_middle = (three.open.shift(2) + three.close.shift(2)) / 2
    rising3 = sum(three.up.shift(k, fill_value=False) for k in range(3)) == 3
    falling3 = sum(three.down.shift(k, fill_value=False) for k in range(3)) == 3
    long3 = three.body.rolling(3).min() >= SMALL_BODY
    found = {
        "hammer": small & (one.lower >= 0.6) & (one.upper <= 0.1) & (one.size >= 0.8) & fall1,
        "hanging man": small & (one.lower >= 0.6) & (one.upper <= 0.1) & (one.size >= 0.8) & rise1,
        "shooting star": small
        & (one.upper >= 0.6)
        & (one.lower <= 0.1)
        & (one.size >= 0.8)
        & rise1,
        "doji": (one.body <= 0.05) & (one.size >= 0.5),
        "long rising candle": one.up & (one.body >= 1.5) & (one.upper + one.lower <= 0.1),
        "long falling candle": one.down & (one.body >= 1.5) & (one.upper + one.lower <= 0.1),
        "bullish engulfing": fall2 & two.up & two.down.shift(1, fill_value=False) & around,
        "bearish engulfing": rise2 & two.down & two.up.shift(1, fill_value=False) & around,
        "bullish harami": fall2
        & two.up
        & two.down.shift(1, fill_value=False)
        & inside
        & long_before,
        "bearish harami": rise2
        & two.down
        & two.up.shift(1, fill_value=False)
        & inside
        & long_before,
        "piercing line": fall2
        & two.up
        & two.down.shift(1, fill_value=False)
        & long_before
        & (two.open < two.close.shift(1))
        & (two.close > middle_before)
        & (two.close < two.open.shift(1)),
        "dark cloud": rise2
        & two.down
        & two.up.shift(1, fill_value=False)
        & long_before
        & (two.open > two.close.shift(1))
        & (two.close < middle_before)
        & (two.close > two.open.shift(1)),
        "morning star": fall3
        & star
        & three.down.shift(2, fill_value=False)
        & three.up
        & (three.close > star_middle),
        "evening star": rise3
        & star
        & three.up.shift(2, fill_value=False)
        & three.down
        & (three.close < star_middle),
        "three rising candles": rising3 & long3 & (three.close.diff().rolling(2).min() > 0),
        "three falling candles": falling3 & long3 & (three.close.diff().rolling(2).max() < 0),
        "inside bar": (df["high"] < df["high"].shift(1)) & (df["low"] > df["low"].shift(1)),
        "outside bar": (df["high"] > df["high"].shift(1)) & (df["low"] < df["low"].shift(1)),
    }
    return pd.DataFrame(found, index=df.index).astype(bool)
