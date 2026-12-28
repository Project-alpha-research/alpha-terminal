"""How markets move together, on ordinary days and while the stock market is falling.

Why it is built this way: two markets that look separate over ten years can fall on the same days,
and that is when it matters. A day counts as falling by what was known the day before (SPY closed
at least 10% below its highest close of the last 252 bars). Sorting days by their own return would
make correlations look higher or lower by itself (Forbes and Rigobon, 2002).

Markets keep different days, so returns run from one common day to the next: a coin's weekend is
in its Monday, as it is for a stock.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from alpha_validation.bootstrap import stationary_bootstrap_indices

HIGH_BARS = 252
FALL = 0.10
MIN_DAYS = 60
APART = 20  # falling days with no more calm days than this between them are one fall
DRAWS = 1000


def weather(close: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """For each day asked: True in a fall, False on an ordinary day, None before the first close.

    `close` is SPY's. The newest close from before the day decides, never the day's own.
    """
    known = close.dropna()
    top = known.rolling(HIGH_BARS, min_periods=1).max()
    down = known <= (1 - FALL) * top + 1e-9 * top
    row = known.index.searchsorted(days, side="left") - 1
    found = [None if i < 0 else bool(down.iloc[i]) for i in row]
    return pd.Series(found, index=days, dtype=object)


def common_returns(closes: dict[str, pd.Series]) -> pd.DataFrame:
    """Returns from one day that all markets have to the next such day."""
    table = pd.concat(closes, axis=1, join="inner").dropna()
    return table.pct_change().iloc[1:]


def middle(corr: np.ndarray) -> float:
    """The mean correlation over all pairs."""
    return float(corr[np.triu_indices(len(corr), 1)].mean())


def _corr(rows: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.atleast_2d(np.corrcoef(rows, rowvar=False))


def falls(down: np.ndarray) -> int:
    """How many separate falls the falling days come from."""
    rows = np.flatnonzero(down)
    return int(len(rows) > 0) + int((np.diff(rows) > APART + 1).sum())


def compare(returns: pd.DataFrame, fell: pd.Series, seed_text: str) -> dict:
    """Correlations on calm and on falling days, and the range of the difference of their means.

    The range redraws whole blocks of days, so days that belong together stay together. It is
    `None` when either side has fewer than `MIN_DAYS` days. Links between markets also drift for
    other reasons. With only a few falls the range is then too narrow (in made-up markets of ten
    years it missed 0 in about 1 of 4 cases), so `falls` belongs beside it.
    """
    known = fell.reindex(returns.index)
    keep = known.notna().to_numpy()
    rows, down = returns.to_numpy(dtype=float)[keep], known[keep].astype(bool).to_numpy()
    found = {
        "calm": _corr(rows[~down]) if (~down).sum() > 2 else None,
        "falling": _corr(rows[down]) if down.sum() > 2 else None,
        "calm_days": int((~down).sum()),
        "falling_days": int(down.sum()),
        "falls": falls(down),
        "range": None,
    }
    if min(found["calm_days"], found["falling_days"]) < MIN_DAYS:
        return found
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8]))
    drawn = stationary_bootstrap_indices(len(rows), mean_block=20, n_resamples=DRAWS, rng=rng)
    gaps = []
    for pick in drawn:
        side = down[pick]
        if min(side.sum(), (~side).sum()) > 20:
            gaps.append(middle(_corr(rows[pick][side])) - middle(_corr(rows[pick][~side])))
    if len(gaps) > DRAWS // 2:
        found["range"] = tuple(float(v) for v in np.nanpercentile(gaps, [2.5, 97.5]))
    return found
