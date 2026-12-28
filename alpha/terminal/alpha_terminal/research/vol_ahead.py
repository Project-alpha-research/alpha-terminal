"""How much will a market move in the next days? Four forecasts, scored on days they had not seen.

- `long`: the average of all days so far goes on. It is the yardstick: a forecast that is no nearer
  than this one knows nothing about the next days.
- `month`: the last 21 days go on.
- `weighted`: an average of all past squared moves in which each older day counts 0.94 of the next
  (RiskMetrics, 1996).
- `garch`: GARCH(1,1) (Bollerslev, 1986). The package `arch` finds its numbers once a year on the
  days before that year; between fits only the daily update runs.

Why it is built this way: the four are scored on the same days with one loss, QLIKE, because it
ranks forecasts rightly although the true volatility is never seen, only the moves it made (Patton,
2011). A model that is refitted on all days, or scored on days it was fitted on, looks better than
it is. Everything at bar t uses moves up to t; the moves after t are only the outcome.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from alpha_validation.bootstrap import stationary_bootstrap_indices

WAYS = ("long", "month", "weighted", "garch")
MONTH = 21
KEEP = 0.94
FIRST_FIT = 500
REFIT = 252
DRAWS = 2000


@dataclass(frozen=True)
class Garch:
    """Numbers for daily moves in percent."""

    mean: float
    base: float
    shock: float
    carry: float


Fit = Callable[[np.ndarray], Garch | None]


def fit_garch(moves_pct: np.ndarray) -> Garch | None:
    """The numbers from `arch`; None when its search does not settle."""
    from arch import arch_model

    model = arch_model(moves_pct, mean="Constant", vol="GARCH", p=1, q=1, rescale=False)
    found = model.fit(disp="off", show_warning=False)
    numbers = [float(found.params[name]) for name in ("mu", "omega", "alpha[1]", "beta[1]")]
    if found.convergence_flag != 0 or not all(math.isfinite(v) for v in numbers):
        return None
    return Garch(*numbers)


def long_ahead(moves: np.ndarray, days: int) -> np.ndarray:
    """At each bar the average of all squared moves so far, times `days`; nan in the first month."""
    out = np.cumsum(moves**2) / np.arange(1, len(moves) + 1) * days
    out[: MONTH - 1] = np.nan
    return out


def month_ahead(moves: np.ndarray, days: int) -> np.ndarray:
    """At each bar the expected sum of the next `days` squared moves; nan while not known."""
    sums = np.cumsum(np.r_[0.0, moves**2])
    out = np.full(len(moves), np.nan)
    out[MONTH - 1 :] = (sums[MONTH:] - sums[:-MONTH]) / MONTH * days
    return out


def weighted_ahead(moves: np.ndarray, days: int) -> np.ndarray:
    out, level = np.full(len(moves), np.nan), float(np.mean(moves[:MONTH] ** 2))
    for i in range(MONTH, len(moves)):
        level = KEEP * level + (1 - KEEP) * moves[i] ** 2
        out[i] = level * days
    return out


def _run_garch(pct: np.ndarray, known: int, numbers: Garch) -> np.ndarray:
    """The variance expected for the day after each bar; it starts at the past's own variance."""
    spread = float(np.var(pct[:known]))
    out = np.empty(len(pct))
    for i, move in enumerate(pct):
        shock = (move - numbers.mean) ** 2
        spread = numbers.base + numbers.shock * shock + numbers.carry * spread
        out[i] = spread
    return out


def garch_ahead(moves: np.ndarray, days: int, fit: Fit = fit_garch) -> tuple[np.ndarray, int]:
    """The same as `month_ahead` from GARCH, and how many yearly fits did not settle.

    The fit of bar s uses the moves before s and serves the bars from s to the next fit. When it
    does not settle, last year's numbers go on.
    """
    pct, out, failed = 100 * moves, np.full(len(moves), np.nan), 0
    numbers: Garch | None = None
    for start in range(FIRST_FIT, len(moves), REFIT):
        found = fit(pct[:start])
        failed += found is None
        numbers = found or numbers
        if numbers is None:
            continue
        end = min(start + REFIT, len(moves))
        ahead = _run_garch(pct[:end], start, numbers)[start:end]
        total, lasting = np.zeros(end - start), numbers.shock + numbers.carry
        for _ in range(days):
            total += ahead
            ahead = numbers.base + lasting * ahead
        out[start:end] = total / 1e4
    return out, failed


def came(moves: np.ndarray, days: int) -> np.ndarray:
    """The outcome: the sum of the `days` squared moves after each bar; nan where it is not over."""
    sums, out = np.cumsum(np.r_[0.0, moves**2]), np.full(len(moves), np.nan)
    out[: len(moves) - days] = sums[days + 1 :] - sums[1:-days]
    return out


def loss(forecast: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """QLIKE: 0 for a perfect forecast, higher is worse; too low costs more than too high."""
    ratio = outcome / forecast
    return ratio - np.log(ratio) - 1


def score(ahead: dict[str, np.ndarray], outcome: np.ndarray, days: int, seed_text: str) -> dict:
    """Mean loss and middle miss of each way, on days `days` apart that all of them have.

    `gap` is the loss of `long` less that of the way (above 0: the way was nearer), with its 95%
    range from redrawn blocks of these days. The miss compares standard deviations.
    """
    table = np.column_stack([*ahead.values(), outcome])
    good = np.flatnonzero((np.isfinite(table) & (table > 0)).all(axis=1))
    if not len(good):
        return {"count": 0, "ways": {}, "rows": good}
    rows = np.array([i for i in range(good[0], good[-1] + 1, days) if i in set(good.tolist())])
    losses = {way: loss(line[rows], outcome[rows]) for way, line in ahead.items()}
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8]))
    drawn = None
    if len(rows) >= 30:
        block = max(1.0, len(rows) ** (1 / 3))
        drawn = stationary_bootstrap_indices(
            len(rows), mean_block=block, n_resamples=DRAWS, rng=rng
        )
    ways = {}
    for way, line in ahead.items():
        gap = losses["long"] - losses[way]
        limits = None if drawn is None else np.percentile(gap[drawn].mean(axis=1), [2.5, 97.5])
        ways[way] = {
            "loss": float(losses[way].mean()),
            "miss": float(np.median(np.abs(np.sqrt(line[rows] / outcome[rows]) - 1))),
            "gap": float(gap.mean()),
            "range": None if limits is None else (float(limits[0]), float(limits[1])),
        }
    return {"count": len(rows), "ways": ways, "rows": rows}
