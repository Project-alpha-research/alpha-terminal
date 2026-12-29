"""The curve and the entries of one run, placed on the bars of the whole window.

Why it is built this way: a script may shorten its frame, so its curve can have fewer bars than the
window it was given. Runs can be compared bar by bar only after each is matched to the window by
time.
"""

from __future__ import annotations

import numpy as np
from lse_terminal.backtest.contract import BacktestResult

from alpha_terminal.engine import accounting


def on_bars(times: np.ndarray, values: np.ndarray, window: np.ndarray, before: float) -> np.ndarray:
    """A curve placed on the bars at the times `window`, matched by time.

    A bar the curve does not have carries its last value, and `before` until its first one.
    Matching by position would put the values on the wrong bars.
    """
    last = np.searchsorted(times, window, side="right") - 1
    held = values[np.maximum(last, 0)] if len(values) else np.zeros(len(window))
    return np.where(last >= 0, held, before)


def on_window(result: BacktestResult, window: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """The equity and the trade entries on the window's bars.

    A script may shorten its frame (`dropna`), and then its curve has fewer bars than the window,
    by an amount that depends on its parameters. Folds are cut on the window, so a bar the script
    dropped carries the last equity (the capital before its first bar), and a trade's entry is the
    window bar with the same time.
    """
    stamps = np.array([t for t, _ in result.equity_curve], dtype="int64")
    values = np.array([e for _, e in result.equity_curve], dtype="float64")
    if len(stamps) == len(window) and np.array_equal(stamps, window):
        return values, [accounting._bars(t)[0] for t in result.trades]
    equity = on_bars(stamps, values, window, float(result.initial_capital))
    entries = [int(np.searchsorted(window, stamps[accounting._bars(t)[0]])) for t in result.trades]
    return equity, entries
