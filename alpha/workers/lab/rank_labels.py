"""What the ranking model learns from: each day's outcomes, and the same outcomes handed on.

Kept apart from `rank_markets.py` because it needs numpy only, so the terminal's own tests can
check it on a machine without the lab.
"""

from __future__ import annotations

import math

import numpy as np


def labels(opened: np.ndarray, horizon: int) -> np.ndarray:
    """Return from the next open to the open `horizon` days later, as a z-score within the day."""
    out = np.full(opened.shape, np.nan)
    last = len(opened) - 1 - horizon
    if last > 0:
        out[:last] = opened[1 + horizon :] / opened[1 : 1 + last] - 1
    counts = np.isfinite(out).sum(axis=1)
    out[counts < 2] = np.nan
    usable = counts >= 2
    kept = out[usable]
    spread = np.nanstd(kept, axis=1, ddof=1, keepdims=True)
    spread[spread == 0] = np.nan
    out[usable] = (kept - np.nanmean(kept, axis=1, keepdims=True)) / spread
    return out


def rings(markets: int, count: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Up to `count` different orders of the markets around a circle (three markets have two)."""
    found: dict[tuple, None] = {}
    while len(found) < min(count, math.factorial(markets - 1)):
        found[(0, *(1 + rng.permutation(markets - 1)).tolist())] = None
    return [np.array(order) for order in found]


def handed_on(label: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Each market learns the outcomes of the next market on the ring, on every day the same one.

    Neighbouring days share most of an outcome, and a model learns slow patterns from that. Labels
    mixed on each day alone lose it, and the models taught by them then look calmer than a model
    that found nothing. A market with no outcome on a day is passed over on that day.
    """
    out = label.copy()
    for row in out:
        held = ring[np.isfinite(row[ring])]
        row[held] = row[np.roll(held, -1)]
    return out
