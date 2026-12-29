"""Two copies of the bars with another future after bar `t`: what a look-ahead check reruns on.

Why it is built this way: a rule that reads later bars is found when those bars change and an
earlier answer moves with them. Another price level alone is not enough. A rule that compares two
later bars with each other (an up day in 3 days) gives the same answer at half the level. So the two
futures differ in all that such a rule can ask: in the quiet one every day falls, the range is small
and nothing is traded; in the wild one every day rises, the range is wide and the volume grows.

The old bars go on after `CHANGED` bars, at the new level, so that a script trades again there: a
check that finds no later trade cannot tell a trade that is gone from one that is still open.

A script that fills at the open of bar `t` may not know the rest of that bar, so the bar can be
hidden too, in one of two pairs. In the flat pair its high, low and close are its open: "the range
is wide" is False there. "The close is not under the open" stays True on a flat bar, so there is a
shaped pair: the bar falls far in the quiet copy and rises far in the wild one. The shaped pair
cannot stand alone, because both its bars have a wide range and a large body.

An exit inside bar `t` may use that bar, as a stop or a limit does, so it cannot be hidden there. It
is widened instead: the high goes up and the low goes down by the same small part of the range. An
order keeps its price on such a bar, and so does the middle of the high and the low. A price made
from the high or the low, which nobody knows before the bar ends, moves.

The widened bar keeps its close, so it cannot show an exit that this close decided. For that the
wild copy can close at its new high or its new low: an order is hit there as before, and a rule that
waited for a close on the other side is not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CHANGED = 60  # bars after the cut that get other prices and another volume
VOLUME_GROWS = 40  # bars; growth over all 60 would end at 50,000 times the start
PRICES = ("open", "high", "low", "close")
# The open, high, low and close of a hidden bar, as parts of its open.
FLAT = (1.0, 1.0, 1.0, 1.0)
FALLS = (1.0, 1.0, 0.70, 0.75)
RISES = (1.0, 1.40, 1.0, 1.35)
WIDER = 0.1  # of the bar's own range, added over its high and under its low


def _later(opens: np.ndarray, high: float, low: float, close: float) -> dict[str, np.ndarray]:
    return {"open": opens, "high": opens * high, "low": opens * low, "close": opens * close}


def _with(df: pd.DataFrame, t: int, prices: dict, volume: np.ndarray, own: float) -> pd.DataFrame:
    """A copy of `df` with these bars after `t`; `own` becomes the volume of bar `t`."""
    # By position: the labels of a frame are the script's business, not ours.
    end = t + 1 + len(volume)
    changed = {}
    for name in PRICES:
        # Whole-number and float32 columns cannot hold the new prices.
        changed[name] = df[name].to_numpy(dtype="float64", copy=True)
    if len(volume):
        factor = prices["close"][-1] / changed["close"][end - 1]
        for name in PRICES:
            changed[name][end:] *= factor
            changed[name][t + 1 : end] = prices[name]
    if "volume" in df:
        changed["volume"] = df["volume"].to_numpy(dtype="float64", copy=True)
        changed["volume"][t] = own
        changed["volume"][t + 1 : end] = volume
    return df.assign(**changed)


def _hidden(df: pd.DataFrame, t: int, shape: tuple[float, ...]) -> pd.DataFrame:
    df = df.assign(**{name: df[name].astype("float64") for name in PRICES})
    opened = df["open"].iloc[t]
    df.iloc[t, [df.columns.get_loc(name) for name in PRICES]] = [opened * part for part in shape]
    return df


def _widened(df: pd.DataFrame, t: int, closes_at: str | None = None) -> pd.DataFrame:
    high, low = df["high"].astype("float64"), df["low"].astype("float64")
    more = WIDER * (high.iloc[t] - low.iloc[t])
    high.iloc[t] += more
    low.iloc[t] -= more
    df = df.assign(high=high, low=low)
    if closes_at:
        close = df["close"].astype("float64")
        close.iloc[t] = df[closes_at].iloc[t]
        df = df.assign(close=close)
    return df


def changed_copies(
    df: pd.DataFrame,
    t: int,
    hide: bool = False,
    shaped: bool = False,
    widen: bool = False,
    closes_at: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The quiet and the wild copy of `df`: the bars up to `t` are the same, those after it are not.

    With `hide`, bar `t` too keeps only what is known at its open: its high, low and close are that
    open or, when `shaped`, a far fall in the quiet copy and a far rise in the wild one. Its volume
    is 0 in the quiet copy and ten times its own in the wild one. With `widen`, only the
    high and the low of bar `t` differ: they lie further apart in both copies. With `closes_at`,
    "high" or "low", the widened bar of the wild copy also closes there. `df` itself is not changed.
    """
    n = min(CHANGED, len(df) - t - 1)
    steps = np.arange(n)
    opened = float(df["open"].iloc[t])
    volumes = df["volume"].iloc[: t + 1] if "volume" in df else pd.Series([0.0])
    largest, own = float(volumes.max()), float(volumes.iloc[-1])
    calm = wild = df
    if widen:
        calm, wild = _widened(df, t), _widened(df, t, closes_at)
    if hide:
        calm, wild = (_hidden(df, t, s) for s in ((FALLS, RISES) if shaped else (FLAT, FLAT)))
    falling = opened * 0.5 * 0.97 ** (steps + 1)
    rising = opened * 2 * 1.03 * 1.09 ** ((steps + 1) // 2) * 1.03 ** (steps // 2)
    grown = 10 * largest * 1.2 ** np.minimum(steps, VOLUME_GROWS)
    return (
        _with(calm, t, _later(falling, 1, 0.999, 0.999), np.zeros(n), 0.0 if hide else own),
        _with(wild, t, _later(rising, 1.05, 0.97, 1.02), grown, 10 * own if hide else own),
    )
