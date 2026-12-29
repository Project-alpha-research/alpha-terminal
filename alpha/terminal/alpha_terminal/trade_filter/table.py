"""The table a trade filter learns from: what was known before each trade, and how alone it was.

Why it is built this way: every column is read on the bar before the entry, so nothing in it knows
the trade. Trades that are open on the same days share one outcome; each gets the weight of the part
that is its own (average uniqueness, López de Prado, Advances in Financial Machine Learning, 2018,
chapter 4). One column is a random number: what the filter seems to get from it is what it seems to
get from nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WARMUP = 252
FEATURES = (
    "return 1", "return 5", "return 20", "return 60", "return 252", "swing 20", "swing now",
    "over mean 50", "over mean 200", "place in year", "volume now", "day range", "random",
)  # fmt: skip


def features(bars: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """One row a bar, from `open, high, low, close, volume`; each value reads bars up to its own."""
    close, volume = bars["close"], bars["volume"]
    step = np.log(close).diff()
    low, high = bars["low"].rolling(WARMUP).min(), bars["high"].rolling(WARMUP).max()
    slow = step.rolling(120).std()
    usual = volume.rolling(20).mean()  # 0 for a currency pair: LSE gives no volume there
    out = {f"return {n}": np.log(close).diff(n) for n in (1, 5, 20, 60, WARMUP)}
    out |= {
        "swing 20": step.rolling(20).std(),
        "swing now": step.rolling(20).std() / slow.where(slow > 0),
        "over mean 50": close / close.rolling(50).mean() - 1,
        "over mean 200": close / close.rolling(200).mean() - 1,
        "place in year": (close - low) / (high - low).where(high > low),
        "volume now": (volume / usual.where(usual > 0)).where(usual != 0, 1.0),
        "day range": (bars["high"] - bars["low"]) / close,
        "random": np.random.default_rng(seed).random(len(bars)),
    }
    return pd.DataFrame(out, index=bars.index)[list(FEATURES)]


def uniqueness(first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """For each trade, the mean of 1 / (trades open) over its days; both ends count, whole days.

    Trades of all markets are counted together, because markets move together.
    """
    first, last = np.asarray(first, dtype=np.int64), np.asarray(last, dtype=np.int64)
    if len(first) == 0:
        return np.empty(0)
    start = int(first.min())
    change = np.zeros(int(last.max()) - start + 2)
    np.add.at(change, first - start, 1)
    np.add.at(change, last - start + 1, -1)
    open_ = np.cumsum(change)[:-1]
    share = np.divide(1.0, open_, out=np.zeros(len(open_)), where=open_ > 0)
    total = np.concatenate([[0.0], np.cumsum(share)])
    return (total[last - start + 1] - total[first - start]) / (last - first + 1)


def past_folds(
    first: np.ndarray, last: np.ndarray, *, parts: int = 5, before: float = 0.4, gap: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(learn, read) positions, each read part after everything it learned from.

    `first` is sorted. The first `before` of the trades are only learned from; the rest is read in
    `parts` stretches. A trade is learned from only when it ended more than `gap` days before the
    stretch begins, so its outcome was known.
    """
    first, last = np.asarray(first), np.asarray(last)
    if np.any(np.diff(first) < 0):
        raise ValueError("the trades must be in the order of their entry")
    folds = []
    for read in np.array_split(np.arange(int(len(first) * before), len(first)), parts):
        if len(read):
            # A stretch begins at a day, not in the middle of one.
            learn = np.flatnonzero(last < first[read[0]] - gap)
            folds.append((learn, read))
    return folds
