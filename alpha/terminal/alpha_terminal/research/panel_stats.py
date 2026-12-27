"""The maths of a panel reading: rank markets by a factor, then read what each third did next.

The readings follow the information coefficient and the quantile returns of the alphalens library:
the rank correlation of the factor with the forward return per day, and the mean forward return per
quantile. The maths comes from pandas, numpy and scipy (`scipy.stats.spearmanr`). The order of days
is fixed so that a value at day t uses data up to the close of day t only. Nothing here decides
anything.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from alpha_terminal.engine.stats import annual_return

MIN_MARKETS = 20
_COLUMNS = ("ic", "top", "mid", "bottom", "all", "turnover", "n")


def forward_returns(
    open_: pd.DataFrame, horizon: int, close: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Row t: bought at the open of day t+1, sold at the open of day t+1+horizon.

    With `close`, a market with no open on the exit day is sold at its newest close from the entry
    day to the day before the exit day. Without that, the last fall of a market that ends is lost.
    """
    held = open_.where(open_ > 0)
    sold = held.shift(-(1 + horizon))
    if close is not None:
        newest = close.where(close > 0)
        if horizon > 1:
            newest = newest.ffill(limit=horizon - 1)
        newest = newest.shift(-horizon)
        newest.iloc[-(1 + horizon) :] = np.nan  # the exit day itself is not in the table yet
        sold = sold.fillna(newest)
    found = sold / held.shift(-1) - 1
    return found.replace([np.inf, -np.inf], np.nan)


def rebalance_rows(factor: pd.DataFrame, horizon: int) -> list[int]:
    """Every horizon-th row, so the periods do not overlap."""
    finite = np.isfinite(factor.to_numpy(dtype=float)).sum(axis=1)
    enough = np.flatnonzero(finite >= MIN_MARKETS)
    if not len(enough):
        return []
    return list(range(int(enough[0]), len(factor) - 1 - horizon, horizon))


def period_table(
    factor: pd.DataFrame, fwd: pd.DataFrame, rows: list[int]
) -> tuple[pd.DataFrame, int]:
    """One row per used rebalance day, indexed by its entry day, and the count of skipped days."""
    values, returns = factor.to_numpy(dtype=float), fwd.to_numpy(dtype=float)
    found: list[tuple] = []
    entries: list = []
    before: set[int] | None = None
    for t in rows:
        held = np.flatnonzero(np.isfinite(values[t]) & np.isfinite(returns[t]))
        n = len(held)
        if n < MIN_MARKETS:
            continue
        x, y = values[t, held], returns[t, held]
        k = n // 3
        order = np.argsort(x, kind="stable")
        bottom, mid, top = order[:k], order[k : n - k], order[n - k :]
        now = set(held[top].tolist())
        turnover = 1.0 if before is None else len(now - before) / k
        before = now
        # A constant side has no ranks; asking scipy anyway only raises a warning.
        ic = spearmanr(x, y).statistic if np.ptp(x) > 0 and np.ptp(y) > 0 else math.nan
        means = (y[top].mean(), y[mid].mean(), y[bottom].mean(), y.mean())
        found.append((ic, *means, turnover, n))
        entries.append(factor.index[t + 1])
    table = pd.DataFrame(found, columns=list(_COLUMNS), index=pd.Index(entries), dtype=float)
    return table, len(rows) - len(found)


def with_costs(table: pd.DataFrame, commission_pct: float) -> pd.DataFrame:
    """The all-markets figure carries no cost: it is the yardstick, not a position."""
    top_net = table["top"] - 2 * commission_pct / 100 * table["turnover"]
    return table.assign(top_net=top_net, spread_net=top_net - table["all"])


def _mean(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else 0.0


def _std(values: pd.Series) -> float:
    return float(values.std(ddof=1)) if len(values) >= 2 else 0.0


def _year(returns: pd.Series, per_year: float) -> float | None:
    """The compounded return a year in percent, by the engine's own formula, like every other
    yearly figure; None when a huge gain over a very short time is too large for a number."""
    if not len(returns):
        return 0.0
    found = annual_return(1.0, float((1 + returns).prod()), len(returns), per_year)
    return found if math.isfinite(found) else None


def _sharpe(values: pd.Series) -> float | None:
    """The Sharpe of one period, or `None` when the returns do not vary."""
    spread = _std(values)
    # Equal returns leave rounding dust, not a spread: a Sharpe on it would be nonsense.
    return _mean(values) / spread if spread > 1e-12 else None


def summarise(table: pd.DataFrame, per_year: float) -> dict:
    """The figures of a table from `with_costs`: returns in percent, never NaN."""
    ic = table["ic"].dropna()
    net = table["top_net"]
    sharpe, spread_sharpe = _sharpe(net), _sharpe(table["spread_net"])
    top_year, all_year = _year(net, per_year), _year(table["all"], per_year)
    return {
        "periods": len(table),
        "ic_days": len(ic),
        "ic_mean": _mean(ic),
        "ic_std": _std(ic),
        "ic_positive": _mean(ic > 0),
        **{name: _mean(table[name]) * 100 for name in ("top", "mid", "bottom", "all")},
        "turnover": _mean(table["turnover"].iloc[1:]),
        "top_year": top_year,
        "all_year": all_year,
        "spread_year": None if top_year is None or all_year is None else top_year - all_year,
        "sharpe": 0.0 if sharpe is None else sharpe * math.sqrt(per_year),
        "period_sharpe": sharpe,
        "spread_sharpe_year": (spread_sharpe or 0.0) * math.sqrt(per_year),
        "spread_sharpe": spread_sharpe,
    }


def split_tables(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp | None]:
    """Earlier part, recent part (the last third of the time), and the first recent entry day."""
    if len(table) < 2:
        return table, table.iloc[0:0], None
    first, last = table.index[0], table.index[-1]
    cut = first + (last - first) * 2 / 3
    earlier, recent = table[table.index < cut], table[table.index >= cut]
    return earlier, recent, recent.index[0] if len(recent) else None
