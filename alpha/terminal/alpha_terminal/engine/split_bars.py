"""Are two copies of one market's bars the same bars, once a split is taken out?

Why it is built this way: after a split the source sends every older bar again, with other prices
and another volume, and none of that is a correction. `changed_closes` answers this for the closes
alone; a script can read every stored column. So one ratio has to explain a whole bar: its prices
by the ratio and its volume by the inverse, or a volume that the source left as it was. Any other
column has to be equal, and a column that only one copy has is named. The hashes differ when this
is asked, so a difference that none of this finds is still said: silence would leave the reader to
blame the script. A bar that no split touched must be equal to the last digit. Past a split the
source has rounded, so prices and volume may be off by 0.1%, and a volume also by one share. The
usual ratio is read at both ends, as in `changed_closes`, because a split can lie inside the common
days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.engine.changed_bars import ENDS, changed_closes
from alpha_terminal.engine.recorded import Recorded
from alpha_terminal.text import cut, day, minute

PRICES = ("open", "high", "low", "close")
TOLERANCE = 1e-3  # 0.1%, as in `changed_closes`


@dataclass(frozen=True)
class SplitBars:
    same: bool  # every common bar is equal, or a split explains it
    splits: tuple[tuple[float, int], ...]  # each price ratio, new to old, and how many bars it has


def _explained(old: pd.DataFrame, new: pd.DataFrame, ratio: float) -> np.ndarray:
    """The bars whose prices moved by `ratio`, with a volume that fits and all else equal."""
    prices = [name for name in PRICES if name in old]
    moved = np.isclose(new[prices], old[prices] * ratio, rtol=TOLERANCE, atol=0, equal_nan=True)
    others = old.columns.difference([*prices, "volume"])
    fits = moved.all(axis=1) & _equal(old[others], new[others])
    if "volume" not in old:
        return fits
    # One share lost to rounding in the old copy is 1 / ratio shares in the new one.
    share = max(1.0, 1 / ratio)
    before, after = old["volume"], new["volume"]
    volume = np.isclose(after, before / ratio, rtol=TOLERANCE, atol=share, equal_nan=True)
    return fits & (volume | (after == before).to_numpy())


def _equal(old: pd.DataFrame, new: pd.DataFrame) -> np.ndarray:
    return ((old == new) | (old.isna() & new.isna())).all(axis=1).to_numpy()


def past_split(old: pd.DataFrame, new: pd.DataFrame) -> SplitBars:
    """Compare every column that both copies have, on the bars that both hold."""
    shared = [name for name in old.columns if name in new.columns and name != "ts"]
    one, two = (frame.drop_duplicates("ts").set_index("ts")[shared] for frame in (old, new))
    common = one.index.intersection(two.index)
    one, two = one.loc[common], two.loc[common]
    known = _equal(one, two)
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


def _values_line(first: Recorded, second: Recorded, *, daily: bool) -> tuple[str, str]:
    """The values of the bars both runs hold: the sentences, and "bars", "split" or ""."""
    found = changed_closes(first.bars, second.bars)
    unit = "days" if daily else "bars"
    if not found.common:
        return f"The two runs hold no common {unit}.", ""
    line = f"On the {found.common:,} {unit} both hold, "
    if count := len(found.changed):
        when = (day if daily else minute)(found.changed[0])
        said = f"1 close differs by more than 0.1%, on {when}"
        if count > 1:
            said = f"{count:,} closes differ by more than 0.1%, the first on {when}"
        return f"{line}{said}. The source changed its data.", "bars"
    line += "0 closes differ."
    values = past_split(first.bars, second.bars)
    for ratio, count in values.splits:
        line += (
            f" A split accounts for {count:,} of them: there the prices of run {second.run} are "
            f"{ratio:.4g} times those of run {first.run}."
        )
    if not values.same:
        return f"{line} Other values of these bars differ.", "bars"
    if values.splits:
        return f"{line} Past the split, no price differs by more than 0.1%.", "split"
    return line, ""


def bars_line(
    first: Recorded, second: Recorded, *, daily: bool, same_dates: bool
) -> tuple[str, str]:
    """What differs in the bars of two runs on one market whose stored bars have another hash.

    The sentences, and the kind of difference: "bars", "split", or "" when the dates explain it.
    """
    line, changed = _values_line(first, second, daily=daily)
    one, two = list(first.bars.columns), list(second.bars.columns)
    for run, here, there in ((first.run, one, two), (second.run, two, one)):
        if alone := [name for name in here if name not in there]:
            word = "column" if len(alone) == 1 else "columns"
            line += f" Only run {run} has the bar {word} {cut(', '.join(alone), 60)}."
            changed = "bars"
    if not changed and (same_dates or one != two):
        line += " The two copies still differ, in their days, order or number format."
        changed = "bars"
    return line, changed
