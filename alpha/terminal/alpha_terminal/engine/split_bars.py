"""Are two copies of one market's bars the same bars, once a split is taken out?

Why it is built this way: after a split the source sends every older bar again, with other prices
and another volume, and none of that is a correction. `changed_closes` answers this for the closes
alone; a script also reads the open, high, low and volume. So one ratio has to explain a whole bar:
its prices by the ratio and its volume by the inverse, or a volume that the source left as it was.
A bar that no split touched must be equal to the last digit. Past a split the source has rounded, so
prices and volume may be off by 0.1%, and a volume also by one share. The usual ratio is read at
both ends, as in `changed_closes`, because a split can lie inside the common days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.engine.changed_bars import ENDS

PRICES = ["open", "high", "low", "close"]
TOLERANCE = 1e-3  # 0.1%, as in `changed_closes`


@dataclass(frozen=True)
class SplitBars:
    same: bool  # every common bar is equal, or a split explains it
    splits: tuple[tuple[float, int], ...]  # each price ratio, new to old, and how many bars it has


def _explained(old: pd.DataFrame, new: pd.DataFrame, ratio: float) -> np.ndarray:
    """The bars whose prices moved by `ratio`, with a volume that fits."""
    prices = np.isclose(new[PRICES], old[PRICES] * ratio, rtol=TOLERANCE, atol=0, equal_nan=True)
    # One share lost to rounding in the old copy is 1 / ratio shares in the new one.
    share = max(1.0, 1 / ratio)
    before, after = old["volume"], new["volume"]
    volume = np.isclose(after, before / ratio, rtol=TOLERANCE, atol=share, equal_nan=True)
    return prices.all(axis=1) & (volume | (after == before).to_numpy())


def past_split(old: pd.DataFrame, new: pd.DataFrame) -> SplitBars:
    """Compare every price and the volume of the bars that both copies hold."""
    one, two = (
        frame.drop_duplicates("ts").set_index("ts")[[*PRICES, "volume"]].astype("float64")
        for frame in (old, new)
    )
    common = one.index.intersection(two.index)
    one, two = one.loc[common], two.loc[common]
    known = ((one == two) | (one.isna() & two.isna())).all(axis=1).to_numpy()
    ratio = (two["close"] / one["close"]).dropna()
    splits: list[tuple[float, int]] = []
    for usual in dict.fromkeys(float(part.median()) for part in (ratio[:ENDS], ratio[-ENDS:])):
        if not 0 < usual < np.inf or abs(usual - 1) <= TOLERANCE:
            continue
        found = _explained(one, two, usual) & ~known
        known = known | found
        if splits and abs(usual / splits[0][0] - 1) <= TOLERANCE:  # one split, rounded two ways
            splits[0] = (splits[0][0], splits[0][1] + int(found.sum()))
        elif found.any():
            splits.append((usual, int(found.sum())))
    return SplitBars(bool(known.all()), tuple(splits))
