"""Is one run's Sharpe higher than another's? Both runs resampled on the same days.

Why it is built this way: two runs on one market share most of their good and bad days, so their
separate Sharpe ranges overlap even when one is steadily better. Drawing the same days for both
keeps what they share out of the difference (the paired idea of Ledoit and Wolf, 2008; this is the
plain percentile range of it, not their studentised test). Blocks of days keep calm and wild spells
together. It is a reading of the days both runs saw; it picks no winner.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd

from alpha_validation.bootstrap import stationary_bootstrap_indices

MIN_DAYS = 60
RESAMPLES = 2000
_CHUNK = 200  # index rows held at once; 20,000 bars then take about 100 MB


def _sharpe(rows: np.ndarray, scale: float) -> np.ndarray:
    spread = rows.std(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(spread > 0, rows.mean(axis=-1) / spread, np.nan) * scale


def sharpe_difference(
    first: pd.Series, second: pd.Series, bars_per_year: float, seed_text: str
) -> dict | None:
    """The second Sharpe less the first on their common bars, with its 95% range.

    `None` when fewer than `MIN_DAYS` bars are common or a series does not vary. The series hold
    per-bar returns by epoch seconds.
    """
    pair = pd.concat([first, second], axis=1, join="inner").dropna().to_numpy(dtype="float64")
    if len(pair) < MIN_DAYS or not (np.ptp(pair, axis=0) > 0).all():
        return None
    scale = math.sqrt(bars_per_year)
    one, two = _sharpe(pair.T, scale)
    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8])
    rng = np.random.default_rng(seed)
    drawn = []
    for _ in range(RESAMPLES // _CHUNK):
        rows = stationary_bootstrap_indices(
            len(pair), mean_block=max(1.0, len(pair) ** (1 / 3)), n_resamples=_CHUNK, rng=rng
        )
        drawn.append(_sharpe(pair[rows, 1], scale) - _sharpe(pair[rows, 0], scale))
    differences = np.concatenate(drawn)
    low, high = np.nanpercentile(differences, [2.5, 97.5])
    return {
        "bars": len(pair),
        "first": float(one),
        "second": float(two),
        "difference": float(two - one),
        "low": float(low),
        "high": float(high),
    }
