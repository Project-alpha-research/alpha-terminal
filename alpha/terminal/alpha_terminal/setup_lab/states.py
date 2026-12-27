"""What each daily bar looked like at its own close, in a few fixed words per question.

These are the slices of "when does it work?". They are fixed here, before any result is seen, so
nobody can move an edge until a slice looks good. Every label of bar t is read from bars up to t:
the limits of the thirds come from the bars before t alone, so a later calm or wild year never
moves an earlier bar to another third. None means "not known yet" (too little history, no volume).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TREND_BARS = 200
VOL_BARS = 20
THIRD_BARS = 252
THIRD_MIN = 60
HIGH_BARS = 60
FALLS = (0.05, 0.15)
GAP = 0.005
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

# The questions in printing order, each with its labels.
QUESTIONS: dict[str, tuple[str, ...]] = {
    "weekday": WEEKDAYS,
    "200-bar average": ("above", "below"),
    "volatility": ("calm third", "middle third", "wild third"),
    "fall from the 60-bar high": ("under 5%", "5% to 15%", "over 15%"),
    "wick": ("long upper", "long lower", "neither"),
    "volume": ("low third", "middle third", "high third"),
    "gap at the open": ("down 0.5% or more", "small", "up 0.5% or more"),
}


def _labels(known: pd.Series, choices: list[tuple[pd.Series, str]], other: str) -> pd.Series:
    picked = np.select([mask.to_numpy() for mask, _ in choices], [w for _, w in choices], other)
    return pd.Series(picked, index=known.index, dtype=object).where(known, None)


def _third(values: pd.Series, words: tuple[str, str, str]) -> pd.Series:
    """The third of `values` among the values of the bars before it."""
    past = values.shift(1).rolling(THIRD_BARS, min_periods=THIRD_MIN)
    low, high = past.quantile(1 / 3), past.quantile(2 / 3)
    known = values.notna() & low.notna()
    return _labels(known, [(values <= low, words[0]), (values > high, words[2])], words[1])


def states(df: pd.DataFrame) -> pd.DataFrame:
    """One column per question of `QUESTIONS`: one label (or None) for each bar of the frame."""
    opened, high, low, close = (df[name].astype(float) for name in ("open", "high", "low", "close"))
    always = pd.Series(True, index=df.index)
    average = close.rolling(TREND_BARS).mean()
    moves = np.log(close).diff().rolling(VOL_BARS).std()
    fall = 1 - close / high.rolling(HIGH_BARS).max()
    size = high - low
    upper = high - np.maximum(opened, close)
    lower = np.minimum(opened, close) - low
    gap = opened / close.shift(1) - 1
    volume = df["volume"].astype(float)
    # A market that reports no volume holds 0 or nothing; neither can be ranked.
    volume = volume.where(volume > 0)
    days = pd.to_datetime(df["ts"], unit="s").dt.day_name()
    vol_words, volume_words = QUESTIONS["volatility"], QUESTIONS["volume"]
    return pd.DataFrame(
        {
            "weekday": days.astype(object),
            "200-bar average": _labels(average.notna(), [(close > average, "above")], "below"),
            "volatility": _third(moves, vol_words),
            "fall from the 60-bar high": _labels(
                fall.notna(), [(fall < FALLS[0], "under 5%"), (fall <= FALLS[1], "5% to 15%")],
                "over 15%",
            ),
            "wick": _labels(
                always,
                [
                    ((upper >= size / 2) & (upper > lower), "long upper"),
                    ((lower >= size / 2) & (lower > upper), "long lower"),
                ],
                "neither",
            ),
            "volume": _third(volume, volume_words),
            "gap at the open": _labels(
                gap.notna(), [(gap <= -GAP, "down 0.5% or more"), (gap >= GAP, "up 0.5% or more")],
                "small",
            ),
        }
    )  # fmt: skip
