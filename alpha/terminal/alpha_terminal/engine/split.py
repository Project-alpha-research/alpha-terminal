"""The split reading: one run's earlier part beside its most recent part.

The cut is the last third of the run's own time, read after the run from its bar times, so it
rolls with the data window and cannot change a trade. It is a reading, not a test: nothing
compares the two parts, no figure decides anything, and a part that is too short only gets a
plain sentence. Each part is measured on its own time: the bars a year can change during a run, as
when coins join funds. The return and the Sharpe are the engine's own; the worst fall comes from the
carried metrics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from lse_terminal.backtest.contract import Trade

from alpha_core import DataError
from alpha_terminal.engine.stats import annual_return, measured_bars_per_year, sharpe_per_bar
from alpha_terminal.text import day
from alpha_validation.metrics import max_drawdown, to_returns

MIN_BARS = 30

SPLIT_KEYS: tuple[str, ...] = (
    "alphaSplitDate",
    "alphaEarlierBars",
    "alphaRecentBars",
    "alphaEarlierReturnPerYearPct",
    "alphaRecentReturnPerYearPct",
    "alphaEarlierSharpe",
    "alphaRecentSharpe",
    "alphaEarlierTrades",
    "alphaRecentTrades",
    "alphaEarlierMaxDrawdownPct",
    "alphaRecentMaxDrawdownPct",
)
NOT_COMPUTED = "Split reading not computed: it needs at least 2 bars with time between them."
UNDEFINED = (
    "Some split figures are not defined (too few bars, returns that do not vary, or equity at "
    "or below zero); they are shown as 0."
)


def last_third(first: Any, last: Any) -> Any:
    """Where the recent part begins, between two times of one kind: seconds or timestamps."""
    return first + (last - first) * 2 / 3


def _figures(
    ts: np.ndarray, path: np.ndarray, start: Sequence[float]
) -> tuple[float | None, float | None, float | None]:
    """Return per year (%), Sharpe and worst fall (%); None for a figure that is not defined.

    `start` is the money before the path, when it is known: only the worst fall counts from it.
    """
    try:
        drop = abs(max_drawdown(np.concatenate([start, path]))) * 100
    except DataError:
        drop = None
    per_year = measured_bars_per_year(ts)
    try:
        returns = to_returns(path)
    except DataError:
        return None, None, drop
    if per_year is None:
        return None, None, drop
    growth = annual_return(path[0], path[-1], len(returns), per_year)
    per_bar = sharpe_per_bar(returns)
    return (
        growth if math.isfinite(growth) else None,
        None if per_bar is None else per_bar * math.sqrt(per_year),
        drop,
    )


def _closed_at(trade: Trade) -> float:
    return trade.exit_ts if trade.exit_ts is not None else trade.entry_ts


def split_reading(
    equity_curve: Sequence[Sequence[float]],
    trades: Sequence[Trade],
    capital: float | None = None,
) -> tuple[dict, list[str]]:
    """The figures of both parts and their sentences.

    With `capital`, the earlier part's worst fall counts from it, so it holds the first bar's fall.
    """
    n = len(equity_curve)
    first, last = (equity_curve[0][0], equity_curve[-1][0]) if n else (0.0, 0.0)
    if n < 2 or last <= first:
        empty = {k: "" if k == "alphaSplitDate" else 0 for k in SPLIT_KEYS}
        return empty, [NOT_COMPUTED]

    ts = np.array([p[0] for p in equity_curve], dtype=np.float64)
    equity = np.array([p[1] for p in equity_curve], dtype=np.float64)
    cut = last_third(first, last)
    first_recent = max(1, int(np.searchsorted(ts, cut, side="left")))
    parts = {"Earlier": slice(first_recent), "Recent": slice(first_recent - 1, None)}
    starts = {"Earlier": [] if capital is None else [capital], "Recent": []}
    closed = [_closed_at(t) for t in trades]
    counts = {
        "Earlier": sum(c < cut for c in closed),
        "Recent": sum(c >= cut for c in closed),
    }

    out: dict = {"alphaSplitDate": day(ts[first_recent])}
    notes: list[str] = []
    shown: dict[str, tuple[float, float, float, int]] = {}
    flag = False
    for side, part in parts.items():
        path = equity[part]
        found = _figures(ts[part], path, starts[side])
        flag = flag or None in found
        growth, sharpe, drop = (figure or 0.0 for figure in found)
        bars = len(path) - 1
        out.update(
            {
                f"alpha{side}Bars": bars,
                f"alpha{side}ReturnPerYearPct": growth,
                f"alpha{side}Sharpe": sharpe,
                f"alpha{side}Trades": counts[side],
                f"alpha{side}MaxDrawdownPct": drop,
            }
        )
        shown[side] = (growth, sharpe, drop, counts[side])
        if bars < MIN_BARS or counts[side] == 0:
            notes.append(
                f"The {side.lower()} part has {bars} bars and {counts[side]} trades, "
                "so its numbers say little."
            )

    (eg, es, ed, et), (rg, rs, rd, rt) = shown["Earlier"], shown["Recent"]
    split = out["alphaSplitDate"]
    reading = (
        f"Split reading, earlier part ({day(first)} to {split}) beside recent part "
        f"({split} to {day(last)}, the last third of the bars by time): "
        f"return a year {eg:.1f}% beside {rg:.1f}%; Sharpe {es:.2f} beside {rs:.2f}; "
        f"trades {et} beside {rt}; worst fall {ed:.1f}% beside {rd:.1f}%."
    )
    notes.insert(0, reading)
    if flag:
        notes.append(UNDEFINED)
    return {k: out[k] for k in SPLIT_KEYS}, notes
