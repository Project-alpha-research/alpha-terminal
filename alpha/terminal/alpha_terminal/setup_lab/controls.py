"""Which bars count, what they returned, and random dates to set beside them.

`eligible_returns`, `_capacity` and `sample_dates` are carried byte for byte from Project-ALPHA, so
a setup is read here as it was there. Random dates keep the same spacing as the matches, so the two
sets of returns differ in when they were taken and not in how crowded they are.
"""

from __future__ import annotations

from typing import Any

CLUSTER_GAP_BARS = 10
RANDOM_DRAWS = 2000


def separate_matches(positions: list[int]) -> list[int]:
    """Drop a match within `CLUSTER_GAP_BARS` of the one before it, kept or not.

    A setup that stays true for days is one event, and the chain rule never reads a later bar.
    """
    return [
        position
        for index, position in enumerate(positions)
        if index == 0 or position - positions[index - 1] > CLUSTER_GAP_BARS
    ]


def eligible_returns(
    opened: list[float],
    closed: list[float],
    warmup: int,
    horizon: int,
    cost: float,
    stop: int | None = None,
) -> tuple[Any, Any]:
    """Control positions in `[warmup, stop)` with a complete horizon; stop None is the data end."""
    import numpy as np

    if horizon < 1 or warmup < 0 or len(opened) != len(closed):
        raise ValueError("invalid horizon, warm-up or bar lengths")
    op, cl = np.asarray(opened, dtype=float), np.asarray(closed, dtype=float)
    if not np.all(np.isfinite(op)) or not np.all(np.isfinite(cl)) or np.any(op <= 0):
        raise ValueError("control prices must be finite and opens positive")
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("cost must be finite and non-negative")
    end = len(op) - horizon if stop is None else min(stop, len(op) - horizon)
    positions = np.arange(warmup, max(warmup, end))
    # Future close is the measured outcome, never an input to detection or entry.
    returns = cl[positions + horizon] / op[positions + 1] - 1 - cost
    return positions, returns


def _capacity(size: int) -> int:
    """Most dates more than CLUSTER_GAP_BARS apart that fit in `size` consecutive bars."""
    return (size + CLUSTER_GAP_BARS) // (CLUSTER_GAP_BARS + 1)


def sample_dates(eligible: Any, count: int, rng: Any, draws: int = 1) -> Any:
    """Uniform draws from every spaced subset of a contiguous run of eligible positions.

    Returns one sorted array of `count` positions, or a (draws, count) array when draws > 1.
    """
    import numpy as np

    eligible = np.asarray(eligible)
    if count < 0 or draws < 1:
        raise ValueError("invalid random-date count or number of draws")
    if len(eligible) and np.any(np.diff(eligible) != 1):
        raise ValueError("random-date positions must be one contiguous run of bars")
    slots = len(eligible) - max(0, count - 1) * CLUSTER_GAP_BARS
    if count > slots:
        capacity = _capacity(len(eligible))
        raise ValueError(f"random-date spacing impossible: need {count}, capacity {capacity}")
    # Exact, not rejection: subtracting i * gap from the i-th smallest spaced position maps
    # spaced sets one-to-one onto plain subsets of `slots` positions, so uniform plain
    # subsets give uniform spaced sets in a single draw.
    offsets = np.arange(count) * CLUSTER_GAP_BARS
    picked = np.empty((draws, count), dtype=np.int64)
    for draw in range(draws):
        picked[draw] = np.sort(rng.choice(slots, size=count, replace=False)) + offsets
    out = (eligible[0] if len(eligible) else 0) + picked
    return out[0] if draws == 1 else out
