"""What is left of a backtest when a person trades it: other costs, later fills, jumped stops.

Example prompt: "What is left of run 12 if I act a day late and pay more?"

Why it is built this way: the script runs once, and every row is a new booking of the same trades
with one thing changed. So a difference between two rows comes from that one thing and not from
other trades. The trades go through the accounting of the engine (`engine.accounting.account`), so
the row as tested equals the run. When a fill is late is decided in `engine/late.py`.

It shows rows side by side but chooses no setting of the idea, so a look adds one ledger row and
no try. Every row is a reading: no limit is set on what may be left.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_terminal.engine.accounting import Account, account
from alpha_terminal.engine.checks import break_even_cost
from alpha_terminal.engine.late import MOVES, fill_after_gap, move
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Reading,
    Recorded,
    RecordedError,
    load_run,
    raw_trades,
    record_look,
)
from alpha_terminal.engine.state import call
from alpha_terminal.engine.stats import curve_figures, measured_bars_per_year
from alpha_terminal.engine.walkforward import returns_of
from alpha_terminal.reports.checks_words import break_even_line
from alpha_terminal.reports.words import NOT_DEFINED, text_table

RATES = (0.0, 0.05, 0.10, 0.25, 0.50)  # percent a side
STOCK_OPEN = (
    "On stocks the first price of the day here is a trade outside New York hours, close to the "
    "last close. Read the rows next close and one day later too."
)
OWN_TRADES = "The trades are the script's own. A late person may also have decided differently."
NO_JUMP = "No fill lies at a stop that the price jumped over."


@dataclass(frozen=True)
class _Book:
    """The trades to book again, the bars they count and the capital of the run."""

    trades: list[Trade]
    bars: pd.DataFrame
    capital: float

    def at(self, trades: Sequence[Trade], pct: float) -> tuple[dict, Account, list[Trade]]:
        booked = [copy.copy(trade) for trade in trades]  # `account` writes on what it is given
        got = account(booked, self.bars, self.capital, pct / 100)
        year, sharpe, fall = curve_figures(got.equity_curve, self.capital, got.final_equity)
        returns = returns_of(np.array([equity for _, equity in got.equity_curve]))
        figures = {
            "trades": len(booked),
            "final": got.final_equity,
            "return_pct": (got.final_equity / self.capital - 1) * 100,
            "year_pct": year,
            "sharpe": sharpe if len(returns) > 1 and np.ptp(returns) > 0 else None,
            "worst_fall_pct": fall,
        }
        return figures, got, booked


def _percent(value: float) -> str:
    if not math.isfinite(value):
        return NOT_DEFINED
    return f"{value:.2f}%" if abs(value) < 1e6 else f"{value:.1e}%"


def _rate(pct: float) -> str:
    return f"{pct:.2f}%" if round(pct, 2) == pct else f"{pct:g}%"


def _cells(row: dict) -> list[str]:
    sharpe = NOT_DEFINED if row["sharpe"] is None else f"{row['sharpe']:.2f}"
    return [_percent(row["year_pct"]), sharpe, _percent(row["worst_fall_pct"])]


def _costs(book: _Book, used: float) -> tuple[dict, list[str]]:
    """The same trades at each rate, and what the run's own rate takes in a year."""
    rows = []
    for rate in sorted({*RATES, used}):
        figures, got, booked = book.at(book.trades, rate)
        rows.append({"rate": rate, **figures})
        if rate == used:
            own, own_trades = got, booked
    equity = float(np.mean([value for _, value in own.equity_curve]))
    per_year = measured_bars_per_year(book.bars["ts"].to_numpy("float64"))
    data: dict = {"costs": rows, "turnover": None, "cost_year_pct": None}
    data["break_even"] = break_even_cost(own.final_equity - book.capital, own.cost_total, used)
    lines = []
    if per_year and equity > 0:
        years = len(book.bars) / per_year
        traded = sum(t.qty * (t.entry_price + t.exit_price) for t in own_trades)
        data["turnover"] = traded / equity / years
        data["cost_year_pct"] = own.cost_total / equity / years * 100
        lines.append(
            f"Bought plus sold in a year: {data['turnover']:,.1f} times the average equity. Cost "
            f"at {_rate(used)} a side: {_percent(data['cost_year_pct'])} of it a year."
        )
    return data, [*lines, break_even_line(data["break_even"])]


def _cost_table(rows: Sequence[dict], used: float) -> list[str]:
    table = [["cost a side", "a year", "Sharpe", "worst fall"]]
    for row in rows:
        mark = " (this run)" if row["rate"] == used else ""
        table.append([_rate(row["rate"]) + mark, *_cells(row)])
    return ["1. The same trades and prices at other costs:", text_table(table)]


def _names(rec: Recorded) -> dict[str, str]:
    late = "one day later" if rec.market[1] == "1d" else "one bar later"
    return {
        "tested": "as tested",
        "next_open": "next open",
        "next_close": "next close",
        "day_late": late,
    }


def _fills(book: _Book, rec: Recorded) -> tuple[dict, list[str]]:
    """The rows with late fills and the one with jumped stops, at the run's own cost."""
    names, total = _names(rec), len(book.trades)
    rows, notes = [], []
    for when in ("tested", *MOVES):
        moved = move(book.trades, book.bars, when)
        rows.append(
            {
                "when": when,
                **book.at(moved.trades, rec.cost_pct)[0],
                "too_short": moved.too_short,
                "after_end": moved.after_end,
            }
        )
    for field, said in (
        ("too_short", "were too short to make this late"),
        ("after_end", "would start after the last bar"),
    ):
        # One line for the rows together: the text has to stay short enough for a chat.
        counts = [(row[field], names[row["when"]]) for row in rows if row[field]]
        parts = [
            f"{count} ({name})" if k else f"{count} of {total} trades {said} ({name})"
            for k, (count, name) in enumerate(counts)
        ]
        if parts:
            notes.append(", ".join(parts) + ".")
    stopped, changed = fill_after_gap(book.trades, book.bars)
    gap = {**book.at(stopped, rec.cost_pct)[0], "changed": changed}
    fills = "1 fill changed" if changed == 1 else f"{changed} fills changed"
    notes.append(
        f"Stops after a gap: {fills} from the stop's price to the open of a bar that opened "
        "beyond it."
        if changed
        else NO_JUMP
    )
    return {"fills": rows, "gap": gap}, notes


def _fill_table(data: dict, rec: Recorded) -> list[str]:
    names = _names(rec)
    table = [["filled at", "trades", "return", "a year", "Sharpe", "worst fall"]]
    rows = [(names[row["when"]], row) for row in data["fills"]]
    for name, row in [*rows, ("stops after a gap", data["gap"])]:
        table.append([name, str(row["trades"]), _percent(row["return_pct"]), *_cells(row)])
    cost = f"{_rate(rec.cost_pct)} a side"
    return [f"2. The same trades filled later, at {cost}:", text_table(table)]


def real_costs(run: int) -> Reading:
    """The trades of run `run` at five cost rates, filled later, and with stops after a gap."""
    try:
        rec = load_run(run)
        trades, bars = raw_trades(rec)
    except RecordedError as error:
        return Reading(str(error), {})
    if not trades:
        return Reading(
            f"Run {run} made no trades, so there is nothing to book at other costs or prices.", {}
        )
    book = _Book(trades, bars, rec.capital)
    with call("look"):
        costs, cost_lines = _costs(book, rec.cost_pct)
        fills, fill_lines = _fills(book, rec)
    symbol, frame = rec.market
    lines = [
        rec.headline(),
        *_cost_table(costs["costs"], rec.cost_pct),
        *cost_lines,
        *_fill_table(fills, rec),
        *fill_lines,
        *([STOCK_OPEN] if frame == "1d" and "/" not in symbol else []),
        OWN_TRADES,
        record_look(rec.row, "real_costs", {}),
        SURVIVORS,
    ]
    return Reading("\n".join(lines), {**costs, **fills})
