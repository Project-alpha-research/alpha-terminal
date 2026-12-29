"""How far may a followed idea drift from its test before that is unusual, looked at every day?

Why it is built this way: a range for one day is crossed by luck about once a month when it is
looked at daily. So the limit is set for the whole watch: the test's own days are redrawn in
blocks, each redrawn stretch is watched every day exactly as the real one is, and the limit is the
level that only `rate` of the stretches ever reach, on any day and by any measure together.

The watched figure is Page's cumulative sum (Page, 1954): it adds up each day's distance from the
test's average, in units of the test's usual day, and never goes below 0. So it sees a change that
begins late as well as one on the first day. It is a reading: nothing here stops anything.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_validation.bootstrap import stationary_bootstrap_indices

LOOKS = 250  # daily looks in one watch, about a year of a stock
RATE = 0.05  # the share of unchanged ideas that reach a limit at least once in one watch
DRAWS = 2000
_CHUNK = 250
MIN_PAST = 250


@dataclass(frozen=True)
class Limits:
    """`level[name]` is the height that counts as unusual; `mean` and `spread` are the test's."""

    level: dict[str, float]
    mean: dict[str, float]
    spread: dict[str, float]
    sign: dict[str, int]
    rate: float  # measured share of redrawn stretches that reach any level
    looks: int


def drift(values: np.ndarray, mean: object, spread: object, sign: int) -> np.ndarray:
    """The cumulative sum at each step along the last axis: high means far on the `sign` side."""
    total = np.cumsum(sign * (np.asarray(values, dtype=float) - mean) / spread, axis=-1)
    low = np.minimum(np.minimum.accumulate(total, axis=-1), 0.0)
    return total - low


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8])


def _peaks(past: np.ndarray, sides: list[tuple[int, int]], block: float, looks: int, seed: int):
    """For each redrawn stretch, the highest drift of every measure on any day.

    The test's own average is only an estimate, so each stretch is watched against the average of
    a redrawn test. With the one average for all, new days would cross the limit far too often.
    """
    rng, found = np.random.default_rng(seed), []
    for _ in range(DRAWS // _CHUNK):
        tests, rows = (
            stationary_bootstrap_indices(
                len(past), mean_block=block, n_resamples=_CHUNK, rng=rng, length=length
            )
            for length in (len(past), looks)
        )
        peaks = []
        for column, sign in sides:
            test = past[tests, column]
            mean, spread = test.mean(axis=1, keepdims=True), test.std(axis=1, keepdims=True)
            spread = np.where(spread > 1e-12, spread, past[:, column].std())
            peaks.append(drift(past[rows, column], mean, spread, sign).max(axis=1))
        found.append(np.column_stack(peaks))
    return np.vstack(found)


def _joint(peaks: np.ndarray, rate: float) -> np.ndarray:
    """One height a measure, equally rare for each, that together `rate` of the rows reach."""
    low, high = 0.0, rate
    for _ in range(30):
        part = (low + high) / 2
        level = np.quantile(peaks, 1 - part, axis=0)
        if (peaks > level).any(axis=1).mean() > rate:
            high = part
        else:
            low = part
    return np.quantile(peaks, 1 - low, axis=0)


def limits(
    past: pd.DataFrame,
    sides: dict[str, tuple[str, int]],
    *,
    block: float,
    seed_text: str,
    looks: int = LOOKS,
    rate: float = RATE,
) -> Limits | None:
    """The levels for the measures in `sides`: a name to (column of `past`, +1 high or -1 low).

    `past` holds one row a bar of the test. A column that does not vary has no level and is left
    out. `None` when the test has fewer than `MIN_PAST` rows or nothing varies.
    """
    table = past.dropna()
    if len(table) < MIN_PAST:
        return None
    mean, spread = table.mean(), table.std(ddof=1)
    used = {name: side for name, side in sides.items() if spread[side[0]] > 1e-12}
    if not used:
        return None
    facts = [
        (table.columns.get_loc(column), float(mean[column]), float(spread[column]), sign)
        for column, sign in used.values()
    ]
    asked = [(fact[0], fact[3]) for fact in facts]
    peaks = _peaks(table.to_numpy(dtype=float), asked, max(1.0, block), looks, _seed(seed_text))
    level = _joint(peaks, rate)
    return Limits(
        level=dict(zip(used, level.tolist(), strict=True)),
        mean={name: fact[1] for name, fact in zip(used, facts, strict=True)},
        spread={name: fact[2] for name, fact in zip(used, facts, strict=True)},
        sign={name: fact[3] for name, fact in zip(used, facts, strict=True)},
        rate=float((peaks > level).any(axis=1).mean()),
        looks=looks,
    )


def watch_number(days: int, looks: int = LOOKS) -> int:
    """The number of the watch that the newest of `days` days lies in; the first watch is 1."""
    return max(days - 1, 0) // looks + 1


def days_of_watch(now: pd.DataFrame, number: int, looks: int = LOOKS) -> pd.DataFrame:
    """The days of watch `number`: a watch holds `looks` days, and after it the next begins."""
    return now.iloc[(number - 1) * looks : number * looks]


def watch(
    now: pd.DataFrame, sides: dict[str, tuple[str, int]], found: Limits, number: int | None = None
) -> pd.DataFrame:
    """One row a measure over the days of watch `number`, or of the present watch without one.

    Each watch begins at 0, because the rate of `found` is that of one watch. The limits stay the
    same, so an earlier watch reads today as it read on its last day. Columns: `height` on the last
    day, `level`, `first` (the first day of this watch above the level, else NaT) and `days`.
    """
    part = days_of_watch(now, number or watch_number(len(now), found.looks), found.looks)
    rows = {}
    for name, level in found.level.items():
        values = part[sides[name][0]].to_numpy(dtype=float)
        path = drift(values, found.mean[name], found.spread[name], found.sign[name])
        over = np.flatnonzero(path > level)
        rows[name] = {
            "height": float(path[-1]) if len(path) else 0.0,
            "level": level,
            "first": part.index[over[0]] if len(over) else pd.NaT,
            "days": len(path),
        }
    return pd.DataFrame.from_dict(rows, orient="index")
