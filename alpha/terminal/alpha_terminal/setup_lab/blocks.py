"""Ranges for matches that share the same days: whole calendar blocks are drawn again, not rows.

Fifty markets that match on the same day are one event seen fifty times. Drawing rows again would
treat them as fifty events and give a range that is far too narrow. So the days are cut into blocks
of whole weeks, at least as long as the horizon, and a drawn block brings every match in it, of
every market (the block bootstrap: Kunsch 1989, Annals of Statistics 17(3)). The mean of a draw is
the sum of its values divided by their number, so a crowded block keeps its weight. The blocks are
counted from 1970-01-01 and never from the data, so a longer history does not move them.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

DAY_SECONDS = 86400
BLOCK_DRAWS = 2000


def block_days(horizon: int) -> int:
    """Whole weeks that hold at least `horizon` weekday bars, in calendar days."""
    if horizon < 1:
        raise ValueError("the horizon must be 1 or more")
    return 7 * math.ceil((horizon * 7 / 5 + 1) / 7)


def _generator(seed_text: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8]))


def _ids(ts: np.ndarray, days: int) -> np.ndarray:
    return np.asarray(ts, dtype=np.int64) // (days * DAY_SECONDS)


def _limits(draws: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def mean_range(
    ts: np.ndarray, values: np.ndarray, days: int, seed_text: str
) -> tuple[tuple[float, float] | None, int]:
    """The 95% range of the mean of `values`, and how many blocks hold one. One block: no range."""
    blocks, where = np.unique(_ids(ts, days), return_inverse=True)
    if len(blocks) < 2:
        return None, len(blocks)
    sums = np.bincount(where, weights=np.asarray(values, dtype=float))
    counts = np.bincount(where)
    picked = _generator(seed_text).integers(0, len(blocks), (BLOCK_DRAWS, len(blocks)))
    return _limits(sums[picked].sum(axis=1) / counts[picked].sum(axis=1)), len(blocks)


def paired_range(
    ts: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    in_left: np.ndarray,
    in_right: np.ndarray,
    days: int,
    seed_text: str,
) -> tuple[tuple[float, float] | None, int]:
    """The 95% range of mean(left) minus mean(right), both read from the same drawn blocks.

    `left` and `right` hold a value per bar; the masks say which bars count on each side. A draw
    without a bar on one side has no difference and is left out.
    """
    used = in_left | in_right
    blocks, where = np.unique(_ids(np.asarray(ts)[used], days), return_inverse=True)
    if len(blocks) < 2:
        return None, len(blocks)
    picked = _generator(seed_text).integers(0, len(blocks), (BLOCK_DRAWS, len(blocks)))
    means = []
    for values, mask in ((left, in_left), (right, in_right)):
        kept = mask[used]
        sums = np.bincount(where[kept], np.asarray(values)[used][kept], minlength=len(blocks))
        counts = np.bincount(where[kept], minlength=len(blocks))
        with np.errstate(invalid="ignore", divide="ignore"):
            means.append(sums[picked].sum(axis=1) / counts[picked].sum(axis=1))
    difference = means[0] - means[1]
    difference = difference[np.isfinite(difference)]
    return (_limits(difference) if len(difference) else None), len(blocks)
