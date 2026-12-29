"""Is the market calm or stormy today, said with nothing but the past?

Why it is built this way: the carried model (`alpha_validation.regimes.volatility_regimes`, two
states with one mean and their own variance, Hamilton 1989) fits its numbers on all bars it is
given. So its label for a day in 2018 has seen 2025, and a filter made from it looks better than it
can be. Here the numbers are found once a year on the bars before that year. Between fits only
Hamilton's daily update runs: the chance of each state after today's move, given the moves so far.

The state of bar t is known at the close of bar t. An order made from it fills at the next open.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from lse_terminal.backtest.contract import Trade

from alpha_validation.bootstrap import stationary_bootstrap_indices

FIRST_FIT = 500
REFIT = 252
MIN_EACH = 10
DRAWS = 2000
CALM, STORMY, ONE_STATE = "calm", "stormy", "one state"


@dataclass(frozen=True)
class Switch:
    """Two states, calm first: mean and variance of a move, and the chances to stay or change.

    The carried model gives both states the same mean. With `one_state` it says that a single state
    describes the moves as well, so its two states mean nothing.
    """

    means: tuple[float, float]
    variances: tuple[float, float]
    moves: tuple[tuple[float, float], tuple[float, float]]  # row from, column to
    one_state: bool = False


Fit = Callable[[np.ndarray], Switch | None]


def fit_switch(past: np.ndarray) -> Switch | None:
    """The numbers from the carried model; None when its search does not settle."""
    from alpha_validation.regimes import volatility_regimes

    if not np.ptp(past) > 0:
        return None
    found = volatility_regimes(past, k=2)
    if not found["converged"]:
        return None
    return Switch(
        tuple(found["means"]),
        tuple(found["variances"]),
        tuple(map(tuple, found["transition"])),
        found["one_state"],
    )


def calm_chance(moves: np.ndarray, numbers: Switch) -> np.ndarray:
    """The chance of the calm state after each move: Hamilton's filter with fixed numbers."""
    leave, back = numbers.moves[0][1], numbers.moves[1][0]
    chance = back / (leave + back) if leave + back > 0 else 0.5
    spread = np.array(numbers.variances)
    gaps = (np.asarray(moves)[:, None] - np.array(numbers.means)) ** 2 / spread
    # Scaled by the larger of the two, so that a very large move cannot make both 0.
    logs = -0.5 * (gaps + np.log(spread))
    likely = np.exp(logs - logs.max(axis=1, keepdims=True))
    out = np.empty(len(moves))
    for i, (calm, stormy) in enumerate(likely.tolist()):
        before = chance * (1 - leave) + (1 - chance) * back
        chance = before * calm / (before * calm + (1 - before) * stormy)
        out[i] = chance
    return out


def states(close: np.ndarray, fit: Fit = fit_switch) -> tuple[np.ndarray, int]:
    """ "calm", "stormy", "one state" or None for each bar, and how many yearly fits did not settle.

    The fit of bar s uses the moves into the bars before s and serves the bars from s to the next
    fit. When it does not settle, last year's numbers go on. When it finds one state only, its bars
    are "one state": a market that moves the same all the time has no storm to leave out.
    """
    close = np.asarray(close, dtype=float)
    moves, failed = close[1:] / close[:-1] - 1, 0
    out: np.ndarray = np.full(len(close), None, dtype=object)
    numbers: Switch | None = None
    for start in range(FIRST_FIT, len(close), REFIT):
        found = fit(moves[: start - 1])
        failed += found is None
        numbers = found or numbers
        if numbers is None:
            continue
        end = min(start + REFIT, len(close))
        if numbers.one_state:
            out[start:end] = ONE_STATE
            continue
        chance = calm_chance(moves[: end - 1], numbers)[start - 1 :]
        out[start:end] = np.where(chance >= 0.5, CALM, STORMY)
    return out, failed


def kept(trades: Sequence[Trade], allowed: np.ndarray) -> list[int]:
    """The numbers of the trades whose order was made on an allowed bar: the one before the entry.

    `allowed` holds True, False or None (not known yet) for each bar; None keeps the trade out.
    """
    chosen = []
    for number, trade in enumerate(trades):
        bar = trade._entry_i - 1  # type: ignore[attr-defined]
        if bar >= 0 and allowed[bar] is not None and bool(allowed[bar]):
            chosen.append(number)
    return chosen


def calm_less_stormy(results: np.ndarray, calm: np.ndarray, seed_text: str) -> dict | None:
    """The mean result of a trade in calm less that in stormy markets, with its 95% range.

    Whole runs of neighbouring trades are redrawn with their labels, so each state keeps its own
    spread. (Leaving out as many trades by chance is no fair comparison: a filter for storms leaves
    out exactly the trades with the widest results, so its account would often look extreme without
    any edge.) `None` with fewer than `MIN_EACH` trades in either state.
    """
    results, calm = np.asarray(results, dtype=float), np.asarray(calm, dtype=bool)
    if min(calm.sum(), (~calm).sum()) < MIN_EACH:
        return None
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8]))
    size = len(results)
    rows = stationary_bootstrap_indices(
        size, mean_block=max(1.0, size ** (1 / 3)), n_resamples=DRAWS, rng=rng
    )
    value, inside = results[rows], calm[rows]
    count = inside.sum(axis=1)
    good = (count > 0) & (count < size)
    kept_sum = (value * inside).sum(axis=1)[good]
    gaps = kept_sum / count[good] - (value.sum(axis=1)[good] - kept_sum) / (size - count[good])
    low, high = np.percentile(gaps, [2.5, 97.5])
    return {
        "calm": float(results[calm].mean()),
        "stormy": float(results[~calm].mean()),
        "gap": float(results[calm].mean() - results[~calm].mean()),
        "range": (float(low), float(high)),
    }
