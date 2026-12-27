"""The stop a script planned for a trade, kept beside the trade so a report can speak in R.

Why it is built this way: R is the profit divided by the money risked, and only the script knows the
stop it had in mind. Their trade shape has no stop, and their reader ignores a key it does not know,
so the stop rides on the trade as their bar indexes do. It changes no fill, no size and no figure.
A stop that is not a price on the losing side of the entry is left out and counted.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import pandas as pd
from lse_terminal.backtest.contract import Trade
from lse_terminal.backtest.runner import PythonRunner

from alpha_terminal.engine.state import current, note


def _stop(given: object, trade: Trade) -> float | None:
    try:
        stop = float(given)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(stop) or stop <= 0:
        return None
    risk = trade.entry_price - stop if trade.direction == "long" else stop - trade.entry_price
    return stop if risk > 0 else None


def carry_stops(
    raw: Sequence[dict], trades: Sequence[Trade], bars_of: Callable[[int, dict], tuple[int, int]]
) -> int:
    """Set `_stop` on each trade from the script's `stop` key; return how many were left out.

    `trades` is their reader's answer: the script's trades sorted by entry bar, then exit bar, with
    ties in the script's order. The same stable sort here pairs each trade with its own dict.
    """
    order = sorted(range(len(raw)), key=lambda k: bars_of(k, raw[k]))
    left_out = 0
    for trade, k in zip(trades, order, strict=True):
        given = raw[k].get("stop")
        trade._stop = _stop(given, trade)  # type: ignore[attr-defined]
        left_out += given is not None and trade._stop is None  # type: ignore[attr-defined]
    return left_out


def note_stops(raw: Sequence[dict], trades: Sequence[Trade], df: pd.DataFrame) -> None:
    """Carry the stops of one run; an outside run says in one note when some could not be used."""
    ts, n = df["ts"].to_numpy(dtype="int64"), len(df)

    def bars_of(k: int, trade: dict) -> tuple[int, int]:
        entry = PythonRunner._bar_index(trade, "entry", ts, n, k)
        return entry, PythonRunner._bar_index(trade, "exit", ts, n, k)

    left_out = carry_stops(raw, trades, bars_of)
    if left_out and current().depth == 0:
        note(
            f"{left_out} planned stop(s) are not a price on the losing side of the entry, "
            "so those trades have no R."
        )
