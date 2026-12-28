"""Several ideas in one account: how much money each gets, from past days only, once a month.

Four ways, all long, all adding up to the whole account:
- `equal`: the same for each. It needs no estimate, so it is the yardstick for the others.
- `calm`: one over each idea's volatility.
- `even risk`: each idea adds the same part of the account's risk (Maillard, Roncalli and
  Teiletche, 2010), solved one weight at a time (Griveau-Billion, Richard and Roncalli, 2013).
- `family`: hierarchical risk parity (López de Prado, 2016). Ideas that move together are put in
  one family first, and the risk is halved between families. `scipy` finds the families.

The weights of a month are worked out one day before the money moves. Between two dates each part
grows by itself.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

PAST_DAYS = 252
MIN_DAYS = 60
TINY = 1e-18


def equal(cov: np.ndarray) -> np.ndarray:
    return np.full(len(cov), 1 / len(cov))


def calm(cov: np.ndarray) -> np.ndarray:
    part = 1 / np.sqrt(np.diag(cov))
    return part / part.sum()


def even_risk(cov: np.ndarray) -> np.ndarray:
    """Cyclical coordinate descent on x_i * (cov @ x)_i = 1/n; the answer is scaled to 1."""
    part, share = calm(cov) / np.sqrt(np.diag(cov).mean()), 1 / len(cov)
    for _ in range(500):
        before = part.copy()
        for i in range(len(cov)):
            others = float(cov[i] @ part - cov[i, i] * part[i])
            root = np.sqrt(others * others + 4 * cov[i, i] * share)
            part[i] = (root - others) / (2 * cov[i, i])
        if np.max(np.abs(part - before)) <= 1e-12 * np.max(part):
            break
    return part / part.sum()


def family(cov: np.ndarray) -> np.ndarray:
    if len(cov) == 1:
        return np.ones(1)
    spread = np.sqrt(np.diag(cov))
    near = np.clip(cov / np.outer(spread, spread), -1, 1)
    apart = np.sqrt((1 - near) / 2)
    np.fill_diagonal(apart, 0.0)
    order = leaves_list(linkage(squareform(apart, checks=False), method="single"))
    weight, groups = np.ones(len(cov)), [order]
    while groups:
        group = groups.pop()
        if len(group) < 2:
            continue
        halves = group[: len(group) // 2], group[len(group) // 2 :]
        risk = [_group_risk(cov, half) for half in halves]
        weight[halves[0]] *= risk[1] / (risk[0] + risk[1])
        weight[halves[1]] *= risk[0] / (risk[0] + risk[1])
        groups += halves
    return weight / weight.sum()


def _group_risk(cov: np.ndarray, names: np.ndarray) -> float:
    inside = cov[np.ix_(names, names)]
    part = 1 / np.diag(inside)
    part = part / part.sum()
    return float(part @ inside @ part)


WAYS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "equal": equal,
    "calm": calm,
    "even risk": even_risk,
    "family": family,
}


@dataclass(frozen=True)
class Mix:
    returns: pd.Series  # of the whole account, after the cost of moving money between ideas
    weights: pd.DataFrame  # one row a date on which money was moved
    cost: float  # all of it, as a part of the account


def month_starts(days: pd.DatetimeIndex) -> list[int]:
    """The rows that open a new calendar month, after the first `MIN_DAYS` days."""
    months = days.year * 12 + days.month
    first = np.flatnonzero(np.diff(months) != 0) + 1
    return [int(row) for row in first if row >= MIN_DAYS]


def weights_on(past: pd.DataFrame, way: str) -> np.ndarray:
    """The weights from the rows of `past`; an idea that did not move gets no money.

    When no idea moved, all get the same.
    """
    cov = np.atleast_2d(np.cov(past.to_numpy(dtype=float), rowvar=False))
    moved = np.flatnonzero(np.diag(cov) > TINY)
    weight = np.zeros(past.shape[1])
    if way == "equal" or not len(moved):
        return equal(np.eye(past.shape[1]))
    weight[moved] = WAYS[way](cov[np.ix_(moved, moved)])
    return weight


def mix(returns: pd.DataFrame, way: str, rate: float) -> Mix | None:
    """One account over the ideas in `returns` (one column an idea, one row a common day).

    Money is moved at the last close of a month. The weights use the days before that close, so
    nobody has to know a close to trade at it. `rate` is paid on the money moved, as a fraction.
    `None` without a first date.
    """
    starts = month_starts(returns.index)
    if not starts:
        return None
    table = returns.to_numpy(dtype=float)
    account, held, rows, cost = [], np.zeros(table.shape[1]), [], 0.0
    for start, end in zip(starts, [*starts[1:], len(table)], strict=True):
        want = weights_on(returns.iloc[max(0, start - 1 - PAST_DAYS) : start - 1], way)
        # The first purchase is not a move between ideas.
        paid = rate * float(np.abs(want - held).sum()) if len(rows) else 0.0
        rows.append(want)
        cost += paid
        grown = want * np.cumprod(1 + table[start:end], axis=0)
        worth = grown.sum(axis=1)
        steps = worth / np.r_[1.0, worth[:-1]] - 1
        steps[0] = (1 + steps[0]) * (1 - paid) - 1
        account.append(steps)
        held = grown[-1] / worth[-1]
    index = returns.index
    return Mix(
        pd.Series(np.concatenate(account), index=index[starts[0] :]),
        pd.DataFrame(rows, index=index[starts], columns=returns.columns),
        cost,
    )
