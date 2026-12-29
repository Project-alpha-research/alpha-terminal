"""The figures of one account, with a figure that has no meaning left out and not shown as 0.

Why it is built this way: the engine's statistics put 0 where a figure is not defined and say so in
a note. In a table of two columns a 0 reads as a result: an account that lost everything would show
a worst fall of 0.0% in both parts. So each such figure is None here, and the text says
"not defined".
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_core import DataError
from alpha_terminal.engine import checks
from alpha_terminal.engine.split import UNDEFINED, split_reading
from alpha_terminal.engine.state import CallState, call
from alpha_terminal.engine.stats import (
    NO_LOSS,
    SHARPE_FLAT,
    SORTINO_FLAT,
    honest_stats,
    measured_bars_per_year,
    sharpe_per_bar,
)
from alpha_terminal.research.bars_store import ResearchPanel

# Notes on figures this text does not show, or shows as "not defined".
NOT_SHOWN = (NO_LOSS, SORTINO_FLAT, SHARPE_FLAT, UNDEFINED)

Curve = list[list[float]]


def hold_equally(panel: ResearchPanel, capital: float, rate: float) -> np.ndarray:
    """The account that buys an equal share of each market at its first open and holds to the end.

    A market that begins later waits in cash until its first bar. Both commissions are paid.
    """
    total = np.zeros(len(panel.close))
    share = capital / panel.close.shape[1]
    for symbol in panel.close:
        opened, closed = panel.open[symbol].to_numpy(), panel.close[symbol].ffill().to_numpy()
        first = int(np.flatnonzero(np.isfinite(closed))[0])
        size = share / (1 + rate) / opened[first]
        value = np.where(np.arange(len(closed)) < first, share, size * closed)
        value[-1] -= rate * size * closed[-1]
        total += value
    return total


def as_curve(days: pd.DatetimeIndex, worth: np.ndarray) -> Curve:
    return [[int(t), float(v)] for t, v in zip(days.as_unit("s").asi8, worth, strict=True)]


def _part(side: str, worth: np.ndarray, split: Mapping) -> dict:
    """One part of the split reading; None where the figure is not defined."""
    keys = [f"alpha{side}{name}" for name in ("ReturnPerYearPct", "Sharpe", "MaxDrawdownPct")]
    found = {key: split[key] for key in keys}
    if len(worth) < 2 or worth.min() <= 0:
        return dict.fromkeys(keys)
    if sharpe_per_bar(np.diff(worth) / worth[:-1]) is None:
        found[keys[1]] = None
    return found


def read_curve(
    curve: Curve, trades: Sequence[Trade], capital: float, held: int
) -> tuple[dict, list[str], CallState]:
    """The engine's own figures of one account, the notes that go with them, and its returns."""
    worth = np.array([value for _, value in curve])
    with call("portfolio_test") as state:
        stats = honest_stats(list(trades), curve, capital, curve[-1][1], held, True)
    split, sentences = split_reading(curve, trades)
    # The parts share the day of the cut, as in `split_reading`.
    cut = split["alphaEarlierBars"] + 1
    figures = {
        "return_pct": (curve[-1][1] / capital - 1) * 100,
        "per_year_pct": stats["extended"]["annualizedReturn"],
        "sharpe": None if state.per_bar_sharpe is None else stats["sharpeRatio"],
        "worst_fall_pct": stats["maxDrawdownPct"],
        **split,
        **_part("Earlier", worth[:cut], split),
        **_part("Recent", worth[cut - 1 :], split),
    }
    # The first sentence of the split repeats the table.
    notes = [note for note in [*state.notes, *sentences[1:]] if note not in NOT_SHOWN]
    return figures, notes, state


def sharpe_range(state: CallState, curve: Curve) -> tuple[float, float] | None:
    per_year = measured_bars_per_year(np.array([t for t, _ in curve], dtype=float))
    if per_year is None or len(state.returns) > checks.SHARPE_INTERVAL_MAX_BARS:
        return None
    try:
        return checks.sharpe_interval(state.returns, per_year)
    except DataError:
        return None
