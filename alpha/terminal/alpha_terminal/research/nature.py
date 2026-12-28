"""Does a market carry its moves on, or take them back? Each figure beside random prices.

Why it is built this way: every one of these figures has a value also for prices without memory,
and on a few thousand bars that value is wide. So the same figures are worked out on random copies
of the same market. A copy keeps the size of each day's move and gives it a random direction (the
wild bootstrap of the variance ratio, Kim, 2006), so calm and wild years stay where they were and
cannot pass for a trend. For the question whether wild days come together the copies are the same
days in random order, because random directions keep that.

Formulas: variance ratio (Lo and MacKinlay, 1988, with overlapping steps); half-life from the line
of each day's change on the level before it, `-ln 2 / ln(1 + slope)`; clustering is the mean
correlation of a day's absolute move with those of the 20 days before. Hurst is the carried
`alpha_patterns.cycles.hurst_exponent`. All figures describe the bars they were given.
"""

from __future__ import annotations

import numpy as np

from alpha_patterns.cycles import hurst_exponent
from alpha_terminal.setup_lab.study import generator

STEPS = (5, 20, 60)
CLUSTER_LAGS = 20
MIN_BARS = 250
DRAWS = 500
HURST_DRAWS = 100
CHUNK = 250


def variance_ratios(moves: np.ndarray) -> np.ndarray:
    """One row a series, one column a step of `STEPS`; 1 means no memory over that step."""
    rows = np.atleast_2d(moves)
    if len(rows) > CHUNK:  # so that many copies of a long market do not fill the memory
        parts = [rows[i : i + CHUNK] for i in range(0, len(rows), CHUNK)]
        return np.vstack([variance_ratios(part) for part in parts])
    count = rows.shape[1]
    centred = rows - rows.mean(axis=1, keepdims=True)
    level = np.concatenate([np.zeros((len(rows), 1)), np.cumsum(centred, axis=1)], axis=1)
    one = (centred**2).sum(axis=1) / (count - 1)
    found = []
    for step in STEPS:
        jumps = level[:, step:] - level[:, :-step]
        scale = step * (count - step + 1) * (1 - step / count)
        found.append((jumps**2).sum(axis=1) / scale / one)
    return np.column_stack(found)


def lag_one(moves: np.ndarray) -> np.ndarray:
    rows = np.atleast_2d(moves)
    centred = rows - rows.mean(axis=1, keepdims=True)
    return (centred[:, 1:] * centred[:, :-1]).sum(axis=1) / (centred**2).sum(axis=1)


def clustering(moves: np.ndarray) -> np.ndarray:
    size = np.abs(np.atleast_2d(moves))
    centred = size - size.mean(axis=1, keepdims=True)
    total = (centred**2).sum(axis=1)
    lags = [(centred[:, k:] * centred[:, :-k]).sum(axis=1) for k in range(1, CLUSTER_LAGS + 1)]
    return np.mean(lags, axis=0) / total


def pull(moves: np.ndarray) -> np.ndarray:
    """The slope of each change on the level before it; below 0 pulls back to the mean level."""
    rows = np.atleast_2d(moves)
    level = np.cumsum(rows, axis=1)[:, :-1]
    level = level - level.mean(axis=1, keepdims=True)
    change = rows[:, 1:] - rows[:, 1:].mean(axis=1, keepdims=True)
    return (level * change).sum(axis=1) / (level**2).sum(axis=1)


def half_life(slope: float) -> float | None:
    """Bars until half of a distance from the mean level is gone; None when nothing pulls."""
    return float(-np.log(2) / np.log1p(slope)) if -1 < slope < 0 else None


def _beside(value: float, random: np.ndarray) -> dict:
    low, high = np.percentile(random, [2.5, 97.5])
    return {"value": float(value), "low": float(low), "high": float(high)}


def memory(moves: np.ndarray, seed_text: str, draws: int = DRAWS) -> dict:
    """The variance ratios beside random copies, and how rare the strongest of them is.

    `rare` is the share of copies in which any step stands out at least as much (a joint reading
    of the three steps). `side` is +1 when moves carried on at that step and -1 when they turned.
    `strength` is the distance of that ratio from 1 in units of the spread of the copies: it puts
    markets in order, because a ratio over 60 bars wanders much further by luck than one over 5.
    """
    centred = moves - moves.mean()
    copies = centred * generator(seed_text).choice((-1.0, 1.0), size=(draws, len(moves)))
    own, random = variance_ratios(moves)[0], variance_ratios(copies)
    spread = random.std(axis=0, ddof=1)
    score, scores = (own - 1) / spread, (random - 1) / spread
    best = int(np.abs(score).argmax())
    more = (np.abs(scores).max(axis=1) >= abs(score[best])).sum()
    return {
        "ratios": {step: _beside(own[i], random[:, i]) for i, step in enumerate(STEPS)},
        "step": STEPS[best],
        "side": 1 if own[best] > 1 else -1,
        "strength": float(score[best]),
        "rare": float((1 + more) / (1 + draws)),
        "copies": copies,
    }


def figures(moves: np.ndarray, seed_text: str) -> dict:
    """All figures of one market from its log moves, each beside random prices of its length."""
    found = memory(moves, seed_text)
    copies = found.pop("copies") + moves.mean()
    shuffled = generator(seed_text + "|order").permuted(np.tile(moves, (DRAWS, 1)), axis=1)
    slope = float(pull(moves)[0])
    hurst = [hurst_exponent(copy) for copy in copies[:HURST_DRAWS]]
    return {
        **found,
        "lag_one": _beside(lag_one(moves)[0], lag_one(copies)),
        "hurst": _beside(hurst_exponent(moves), np.array(hurst)),
        "clustering": _beside(clustering(moves)[0], clustering(shuffled)),
        "pull": _beside(slope, pull(copies)),
        "half_life": half_life(slope),
    }


def sentence(found: dict) -> str:
    """The one plain sentence, from the strongest step only."""
    word = "carried on" if found["side"] > 0 else "snapped back"
    seen = f"over {found['step']} bars, where moves {word}"
    count = round(found["rare"] * 1000) / 10
    beside = f"{count:g} in 100 random price series show a sign at least as strong"
    if found["rare"] > 0.05:
        return f"Cannot be told apart from random prices. The strongest sign is {seen}; {beside}."
    kind = "It tended to trend" if found["side"] > 0 else "It tended to snap back"
    return f"{kind}. The strongest sign is {seen}; {beside}."
