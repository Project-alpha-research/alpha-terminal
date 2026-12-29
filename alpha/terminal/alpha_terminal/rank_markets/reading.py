"""What followed the scores: rank correlation, and the top third beside the bottom third.

Everything enters at the next day's open and leaves at the open `horizon` days later. Each day's
list is read, so `horizon` sets of positions overlap; each set is walked on its own, with the
commission on what really changes hands at each open (weights that moved with their prices are
traded back to equal), and their days are then put together. Neighbouring days share most of their
return, so the ranges count only the slow swings of the daily figure (`Series.range`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.stats import t as student

from alpha_terminal.engine.split import last_third

MIN_MARKETS = 3  # fewer cannot make a third


def forward_returns(opened: np.ndarray, horizon: int) -> np.ndarray:
    """Return from the open of t+1 to the open of t+1+horizon; NaN where an open is missing."""
    out = np.full(opened.shape, np.nan)
    last = len(opened) - 1 - horizon
    if last > 0:
        out[:last] = opened[1 + horizon :] / opened[1 : 1 + last] - 1
    return out


def rank_correlation(scores: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Spearman's correlation on each day, over the markets with both; NaN where undefined."""
    both = np.isfinite(scores) & np.isfinite(returns)
    left = pd.DataFrame(np.where(both, scores, np.nan)).rank(axis=1)
    right = pd.DataFrame(np.where(both, returns, np.nan)).rank(axis=1)
    found = left.corrwith(right, axis=1).to_numpy(dtype=float, copy=True)
    found[both.sum(axis=1) < MIN_MARKETS] = np.nan
    return found


def third_weights(
    scores: np.ndarray, returns: np.ndarray, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Equal weights on each day for the top third, the bottom third and all the markets.

    Tied scores are ordered by chance, so the alphabet never picks a market.
    """
    both = np.isfinite(scores) & np.isfinite(returns)
    out = {name: np.zeros(scores.shape) for name in ("top", "bottom", "all")}
    chance = rng.random(scores.shape)
    for t in np.flatnonzero(both.sum(axis=1) >= MIN_MARKETS):
        held = np.flatnonzero(both[t])
        order = held[np.lexsort((chance[t, held], scores[t, held]))]
        k = len(held) // 3
        out["top"][t, order[-k:]] = out["bottom"][t, order[:k]] = 1 / k
        out["all"][t, held] = 1 / len(held)
    return out


def costs_paid(
    weights: np.ndarray, returns: np.ndarray, days: np.ndarray, horizon: int, rate: float
) -> np.ndarray:
    """Commission of each day's list as a share of the money, over the `horizon` separate walks."""
    moved = np.nan_to_num(returns)
    out = np.full(len(weights), np.nan)
    for phase in range(horizon):
        before = np.zeros(weights.shape[1])
        walk = [t for t in range(phase, len(weights), horizon) if days[t]]
        for t in walk:
            out[t] = rate * np.abs(weights[t] - before).sum()
            grown = weights[t] * (1 + moved[t])
            before = grown / grown.sum()
        if walk:
            out[walk[-1]] += rate  # the last positions are sold too
    return out


@dataclass(frozen=True)
class Series:
    """One figure a day over the days that were read, and what is made of it."""

    values: np.ndarray
    recent: np.ndarray  # True on the days of the last third of the time

    def mean(self) -> float:
        return float(self.values.mean())

    def parts(self) -> tuple[float, float]:
        return float(self.values[~self.recent].mean()), float(self.values[self.recent].mean())

    def range(self, horizon: int) -> tuple[float, float] | None:
        """The 95% range of the mean; None when the days are fewer than three horizons.

        The equal-weighted cosine estimator of Lazarus, Lewis, Stock and Watson ("HAR Inference:
        Recommendations for Practice", JBES 2018): the long-run variance is the mean square of the
        first `terms` type-II cosine weights, read with Student's t on as many degrees of freedom.
        They advise 0.4 n^(2/3) terms. A return over `horizon` days has no swing left near one
        cycle in `horizon` days, so the terms stop at a sixth of that. On random scores about 5%
        to 8% of these ranges leave out 0; blocks of days drawn again left it out up to 36% of the
        time.
        """
        n = len(self.values)
        terms = int(min(0.4 * n ** (2 / 3), n / (3 * horizon)))
        if terms < 1:
            return None
        weights = dct(self.values, norm="ortho")[1 : terms + 1]
        wide = float(np.sqrt(np.mean(weights**2) / n) * student.ppf(0.975, terms))
        return self.mean() - wide, self.mean() + wide


def figures(series: dict[str, Series], horizon: int) -> dict[str, dict]:
    """The mean of each series, its range, and the mean of its earlier and its recent part."""
    found = {}
    for name, one in series.items():
        earlier, recent = one.parts()
        found[name] = {
            "mean": one.mean(),
            "range": one.range(horizon),
            "earlier": earlier,
            "recent": recent,
        }
    return found


def read_scores(
    scores: np.ndarray, opened: np.ndarray, index: pd.DatetimeIndex, horizon: int, rate: float,
    seed: int,
) -> tuple[pd.DatetimeIndex, dict[str, Series]]:  # fmt: skip
    """The days that could be read, and one series a figure over them."""
    returns = forward_returns(opened, horizon)
    correlation = rank_correlation(scores, returns)
    weights = third_weights(scores, returns, np.random.default_rng(seed))
    used = weights["all"].any(axis=1)
    index_used = index[used]
    if not len(index_used):
        return index_used, {}
    recent = np.asarray(index_used >= last_third(index_used[0], index_used[-1]))
    after = {}
    for name, held in weights.items():
        gross = (held * np.nan_to_num(returns)).sum(axis=1)
        paid = costs_paid(held, returns, used, horizon, rate)
        after[name], after[f"{name}_cost"] = (gross - paid)[used], paid[used]
    figures = {
        "rank_corr": np.nan_to_num(correlation[used]),  # a day of one score for all says nothing
        "top": after["top"],
        "bottom": after["bottom"],
        "all": after["all"],
        "top_less_all": after["top"] - after["all"],
        # Long the top third and short the bottom third: both sides pay.
        "top_less_bottom": after["top"] - after["bottom"] - 2 * after["bottom_cost"],
    }
    return index_used, {name: Series(values, recent) for name, values in figures.items()}
