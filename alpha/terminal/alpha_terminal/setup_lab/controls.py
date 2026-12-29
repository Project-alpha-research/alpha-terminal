"""Which bars count, what they returned, and random dates to set beside them.

`eligible_returns`, `_capacity` and `sample_dates` are carried from Project-ALPHA, so a setup is
read here as it was there; only the `spacing` of the random dates is ours. Random dates keep the
same spacing as the matches, so the two sets of returns differ in when they were taken and not in
how crowded they are.

A rule is counted in one of two ways. As events, a setup that stays true for days is one match. As
trades, for a rule that is true often, each match counts that has room after the last one kept:
joined as events, "every Tuesday" would be one endless chain and only its first day would count.
"""

from __future__ import annotations

from typing import Any

CLUSTER_GAP_BARS = 10
SPACING = CLUSTER_GAP_BARS + 1  # the smallest distance of two separate matches
RANDOM_DRAWS = 2000
# With fewer matches a range from drawn matches is much too narrow: on returns without an edge the
# "95%" range held the true value in 49% of the cases with 2 matches, 80% with 4 and 89% with 10.
FEW_MATCHES = 10
EVENTS, TRADES = "events", "trades"  # the two ways to count; the ledger keeps these words
# A smaller difference is rounding: on flat bars every date returns the same.
ROUNDING = 1e-12


def separate_matches(positions: list[int]) -> list[int]:
    """Drop a match within `CLUSTER_GAP_BARS` of the one before it, kept or not.

    A setup that stays true for days is one event, and the chain rule never reads a later bar.
    """
    return [
        position
        for index, position in enumerate(positions)
        if index == 0 or position - positions[index - 1] > CLUSTER_GAP_BARS
    ]


def apart(positions: list[int], bars: int) -> list[int]:
    """Keep a match at least `bars` bars after the last one kept; it reads no later bar."""
    kept: list[int] = []
    for position in positions:
        if not kept or position - kept[-1] >= bars:
            kept.append(position)
    return kept


def counted_as(*markets: list[int]) -> str:
    """How to count a rule, from the bars where it is true; each argument is one market.

    `TRADES` when the joining of `separate_matches` leaves out more than half of the matches that
    have room more than 10 bars apart. The choice is not made on the share of the days that are
    joined: a setup that is true for three days in a row joins two thirds of its days and is still
    one event each time.

    It looks at the days of the rule and never at a price or a return. It looks at all days of the
    test, so new bars can change it. That is no look-ahead in a trade, because it only says how a
    finished test is counted.
    """
    separate = sum(len(separate_matches(bars)) for bars in markets)
    room = sum(len(apart(bars, SPACING)) for bars in markets)
    return TRADES if 2 * separate < room else EVENTS


def match_list(bars: list[int], way: str) -> list[int]:
    """The matches before a horizon is known: the separate ones, or as trades every true bar."""
    return bars if way == TRADES else separate_matches(bars)


def kept_matches(bars: list[int], way: str, horizon: int) -> list[int]:
    """The matches that count at one horizon.

    A trade enters at the open after its match and leaves at the close `horizon` bars after the
    match, so the next match may stand `horizon` bars later.
    """
    return apart(bars, horizon) if way == TRADES else separate_matches(bars)


def run_starts(bars: list[int]) -> list[int]:
    """The first bar of each run of bars without a break."""
    return [bar for i, bar in enumerate(bars) if i == 0 or bar - bars[i - 1] > 1]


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


def held_share_and_width(
    eligible: tuple[Any, Any], taken: Any, held: Any, longest: int
) -> tuple[float, float]:
    """The share of the days that the trades hold, and the factor for the width of their range.

    `taken` are the bars of the complete matches, `held` the bars that each was held (or one number
    for all) and `longest` the most bars a trade can be held. Such matches are a large part of the
    market that the random dates come from: their mean less the mean of all bars is (1 - share)
    times the distance between the mean inside and the mean outside, so the spread of the returns
    outside counts too. With an equal spread on both sides the factor is the finite population
    correction, root(1 - share) (Cochran, Sampling Techniques, chapter 2). That alone is wrong for
    a rule that picks calm days. The factor reads returns only for the width of a range.
    """
    import numpy as np

    positions, returns = eligible
    at = np.asarray(taken, dtype=np.int64) - (positions[0] if len(positions) else 0)
    held = np.broadcast_to(held, at.shape)
    share = float(held.sum()) / (len(positions) + longest - 1)
    steps = np.zeros(len(positions) + longest + 1)
    np.add.at(steps, at, 1)
    np.add.at(steps, at + held, -1)
    outside, own = returns[np.cumsum(steps)[: len(positions)] == 0], returns[at]
    ratio = 1.0
    # Equal returns can differ in their last digits, and that is no spread to divide by.
    if len(outside) > 1 and own.std() > ROUNDING:
        ratio = float(outside.var() / own.var())
    return share, float(np.sqrt((1 - share) * (1 - share + share * ratio)))


def scaled(values: Any, middle: float, factor: float) -> Any:
    """`values` with their distance from `middle` times `factor`; a rounding difference is 0."""
    import numpy as np

    moved = middle + (np.asarray(values) - middle) * factor
    return np.where(np.abs(moved) < ROUNDING, 0.0, moved)


def _capacity(size: int, spacing: int = SPACING) -> int:
    """Most dates at least `spacing` bars apart that fit in `size` consecutive bars."""
    return (size + spacing - 1) // spacing


def sample_dates(
    eligible: Any, count: int, rng: Any, draws: int = 1, spacing: int = SPACING
) -> Any:
    """Uniform draws from every spaced subset of a contiguous run of eligible positions.

    `spacing` is the smallest distance of two dates. Returns one sorted array of `count` positions,
    or a (draws, count) array when draws > 1.
    """
    import numpy as np

    eligible = np.asarray(eligible)
    if count < 0 or draws < 1:
        raise ValueError("invalid random-date count or number of draws")
    if len(eligible) and np.any(np.diff(eligible) != 1):
        raise ValueError("random-date positions must be one contiguous run of bars")
    slots = len(eligible) - max(0, count - 1) * (spacing - 1)
    if count > slots:
        capacity = _capacity(len(eligible), spacing)
        raise ValueError(f"random-date spacing impossible: need {count}, capacity {capacity}")
    # Exact, not rejection: subtracting i * gap from the i-th smallest spaced position maps
    # spaced sets one-to-one onto plain subsets of `slots` positions, so uniform plain
    # subsets give uniform spaced sets in a single draw.
    offsets = np.arange(count) * (spacing - 1)
    picked = np.empty((draws, count), dtype=np.int64)
    for draw in range(draws):
        picked[draw] = np.sort(rng.choice(slots, size=count, replace=False)) + offsets
    out = (eligible[0] if len(eligible) else 0) + picked
    return out[0] if draws == 1 else out
