"""A few more numbers about one recorded run, for the deep view of its page.

Why it is built this way: each number answers a question the Sharpe ratio leaves open, and each is a
published formula, ported from Project-ALPHA's toolbox (polars there, numpy here) or taken from
the carried `alpha_validation`. A number that is not defined is `None` and its line says why. They
describe the past of one run; none decides anything.

Sources: expectancy in R, Tharp; Omega at 0, Keating and Shadwick (2002); ulcer index, Martin and
McCann (1989); up and down capture, Morningstar, on calendar months; Sharpe corrected for serial
correlation, Lo (2002), his eta(q) with the lags cut at 10.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_core import DataError
from alpha_validation.metrics import profit_factor

MAX_LAG = 10


def expectancy(trades: Sequence[dict]) -> dict:
    """The mean result per trade in R (with a stop) and in average losses (without one)."""
    in_r = [
        t["pnl_pct"] / 100 / (abs(t["entry_price"] - t["stop"]) / t["entry_price"])
        for t in trades
        if t.get("stop") is not None and t.get("entry_price")
    ]
    pnl = [t["pnl"] for t in trades if t.get("pnl") is not None]
    losses = [-p for p in pnl if p < 0]
    mean_loss = math.fsum(losses) / len(losses) if losses else None
    return {
        "r": math.fsum(in_r) / len(in_r) if in_r else None,
        "r_trades": len(in_r),
        "average_losses": None if mean_loss is None else math.fsum(pnl) / len(pnl) / mean_loss,
    }


def omega(returns: np.ndarray) -> float | None:
    """The sum of the bar gains over the sum of the bar losses."""
    try:
        return profit_factor(returns)
    except DataError:
        return None


def tail_ratio(returns: np.ndarray) -> float | None:
    """The 95th percentile of the bar returns over the size of the 5th."""
    if len(returns) < 20:
        return None
    low, high = np.percentile(returns, [5, 95])
    return float(high / -low) if low < 0 else None


def ulcer_index(equity: np.ndarray) -> float:
    """Root mean square of the fall below the running peak, over every bar."""
    depth = equity / np.maximum.accumulate(equity) - 1.0
    return math.sqrt(float(np.mean(depth**2)))


def recovery_factor(equity: np.ndarray) -> float | None:
    """The net profit over the largest fall, both in account currency."""
    drop = float(np.max(np.maximum.accumulate(equity) - equity))
    return float(equity[-1] - equity[0]) / drop if drop > 0 else None


def monthly(returns: pd.Series) -> pd.Series:
    """Bar returns by epoch seconds, compounded within each UTC calendar month."""
    days = pd.to_datetime(returns.index, unit="s")
    return (1.0 + returns).groupby([days.year, days.month]).prod() - 1.0


def capture(strategy: pd.Series, market: pd.Series) -> dict:
    """Mean compound month of the strategy over the market's, in the market's up and down months."""
    pair = pd.concat([monthly(strategy), monthly(market)], axis=1, join="inner").to_numpy()
    found: dict = {}
    for name, chosen in (("up", pair[pair[:, 1] > 0]), ("down", pair[pair[:, 1] < 0])):
        found[f"{name}_months"] = len(chosen)
        found[name] = None
        if len(chosen) and (chosen > -1).all():
            mean = np.exp(np.log1p(chosen).mean(axis=0)) - 1.0
            found[name] = float(mean[0] / mean[1])
    return found


def lo_sharpe(returns: np.ndarray, bars_per_year: float) -> float | None:
    """The yearly Sharpe after allowing for bars that follow each other."""
    # Equal values can leave a rounding-sized deviation, so look at the values themselves.
    if len(returns) < 3 or not bars_per_year > 1 or not np.ptp(returns) > 0:
        return None
    centred = returns - returns.mean()
    total = float(centred @ centred)
    spread = float(returns.std(ddof=1))
    lags = min(MAX_LAG, len(returns) - 1, math.floor(bars_per_year - 1))
    rho = [float(centred[k:] @ centred[:-k]) / total for k in range(1, lags + 1)]
    scale = bars_per_year + 2 * math.fsum(
        (bars_per_year - k) * r for k, r in enumerate(rho, start=1)
    )
    if not scale > 0:
        return None
    return float(returns.mean()) / spread * bars_per_year / math.sqrt(scale)
