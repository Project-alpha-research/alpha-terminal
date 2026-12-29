"""Two copies of the bars with another future after bar `t`: what a look-ahead check reruns on.

Why it is built this way: a rule that reads later bars is found when those bars change and an
earlier answer moves with them. Another price level alone is not enough. A rule that compares two
later bars with each other (an up day in 3 days) gives the same answer at half the level. So the two
futures differ in all that such a rule can ask: in the quiet one every day falls, the range is small
and nothing is traded; in the wild one every day rises, the range is wide and the volume grows.

The old bars go on after `CHANGED` bars, at the new level, so that a script trades again there: a
check that finds no later trade cannot tell a trade that is gone from one that is still open.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CHANGED = 60  # bars after the cut that get other prices and another volume
VOLUME_GROWS = 40  # bars; growth over all 60 would end at 50,000 times the start
PRICES = ("open", "high", "low", "close")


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


def changed_copies(
    df: pd.DataFrame, t: int, hide: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The quiet and the wild copy of `df`: the bars up to `t` are the same, those after it are not.

    With `hide`, bar `t` too keeps only what is known at its open: its high, low and close are that
    open, and its volume is 0 in the quiet copy and ten times its own in the wild one. `df` itself
    is not changed.
    """
    n = min(CHANGED, len(df) - t - 1)
    steps = np.arange(n)
    opened = float(df["open"].iloc[t])
    volumes = df["volume"].iloc[: t + 1] if "volume" in df else pd.Series([0.0])
    largest, own = float(volumes.max()), float(volumes.iloc[-1])
    if hide:
        df = df.assign(**{name: df[name].astype("float64") for name in PRICES})
        df.iloc[t, [df.columns.get_loc(name) for name in PRICES]] = opened
    falling = opened * 0.5 * 0.97 ** (steps + 1)
    rising = opened * 2 * 1.03 * 1.09 ** ((steps + 1) // 2) * 1.03 ** (steps // 2)
    grown = 10 * largest * 1.2 ** np.minimum(steps, VOLUME_GROWS)
    return (
        _with(df, t, _later(falling, 1, 0.999, 0.999), np.zeros(n), 0.0 if hide else own),
        _with(df, t, _later(rising, 1.05, 0.97, 1.02), grown, 10 * own if hide else own),
    )
