"""What does a new idea bring that the ideas already held do not?

Why it is built this way: a new idea can look good because it repeats an old one. So its daily
returns are set against those of the old ideas (a least-squares line), and only what the line does
not explain is read: a copy leaves nothing, also a copy at half size. The range redraws whole
blocks of days and fits the line again each time. It looks back on days that are known; it is not
a forecast of what the idea will add.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_terminal.setup_lab.study import generator
from alpha_validation.bootstrap import stationary_bootstrap_indices

MIN_DAYS = 60
DRAWS = 1000


def _line(new: np.ndarray, old: np.ndarray) -> tuple[float, np.ndarray]:
    """The mean of `new` that `old` leaves, and the slope on each old idea."""
    table = np.column_stack([np.ones(len(new)), old])
    found = np.linalg.lstsq(table, new, rcond=1e-10)[0]
    return float(found[0]), found[1:]


def left_over(new: pd.Series, old: pd.DataFrame, per_year: float, seed_text: str) -> dict | None:
    """The part of `new` that a mix of the old ideas explains, and what is left a year.

    `explained` is the share of the day-to-day moves (R squared). `left` is the mean left over, a
    year and not compounded, with its 95% range. All series hold the same days. `None` with fewer
    than `MIN_DAYS` days, or when the new idea never moved.
    """
    y, x = new.to_numpy(dtype=float), old.to_numpy(dtype=float)
    if len(y) < MIN_DAYS or not np.ptp(y) > 0:
        return None
    left, slopes = _line(y, x)
    rest = y - left - x @ slopes
    around = y - y.mean()
    drawn = stationary_bootstrap_indices(
        len(y), mean_block=max(1.0, len(y) ** (1 / 3)), n_resamples=DRAWS, rng=generator(seed_text)
    )
    means = [_line(y[rows], x[rows])[0] * per_year for rows in drawn]
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "explained": float(1 - (rest @ rest) / (around @ around)),
        "slopes": dict(zip(old.columns, slopes.tolist(), strict=True)),
        "left": left * per_year,
        "range": (float(low), float(high)),
        "days": len(y),
    }
