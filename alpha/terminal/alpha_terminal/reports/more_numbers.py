"""The table of extra numbers of a run: what one trade is worth, and the market's bad months.

A prompt that leads here: "What is one trade of run 12 worth, and how did it do in bad months?"

Why it is built this way: the report page and the call for the assistant must show the same figures,
so one function makes the table for both. Everything but the captures comes from the stored result
alone. The market comes from the run's own stored bars, so nothing is fetched. The earlier part
stands beside the recent part, cut on the day the split reading named, and the account of each part
starts again at 1. A number that is not defined says why; a 0 in its place would be read as a
result. The formulas are in `reports/numbers.py`.

The page writes no ledger row. The call writes one, which adds no try: nothing is chosen.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Reading,
    RecordedError,
    load_run,
    record_look,
)
from alpha_terminal.engine.run_series import market_by_bar
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.engine.stats import sharpe_per_bar
from alpha_terminal.reports import numbers
from alpha_terminal.reports.words import NOT_DEFINED, text_table

NOT_ON_RECORD = "not on record for this run"
NO_BARS = f"{NOT_DEFINED}: the run's bars cannot be opened"
MISSING = "More numbers: not computed (this run's stored result is missing or damaged)."
NO_SPLIT = "This run has no split date, so the earlier and the recent part are not shown."
BEST_SETTINGS = "These are its best settings, chosen on the same bars."
IN_R = "Average trade in R (trades with a stop)"
IN_LOSSES = "Average trade in average losses (no stop on record)"
OMEGA = "Omega at 0 (bar gains over bar losses)"
TAIL = "Tail ratio (95th percentile bar over the 5th)"
ULCER = "Ulcer index (usual depth below the last peak)"
RECOVERY = "Recovery factor (net profit over largest fall)"
CAPTURE = {
    "up": "Up capture (in months the market rose)",
    "down": "Down capture (in months the market fell)",
}
SHARPE = "Sharpe a year (as if bars were independent)"
CORRECTED = "Sharpe corrected (for bars that follow each other)"
CAPTURE_MEANS = "A capture of 1.00 means: the run's mean month was the market's, in those months."


@dataclass(frozen=True)
class _Part:
    """One column: the bar returns, trades and market moves of the whole run or of a part of it."""

    name: str
    returns: pd.Series  # by epoch seconds
    trades: list[dict]
    market: pd.Series | None  # of the whole run; None when the run's bars cannot be opened


@dataclass(frozen=True)
class _Cell:
    value: float | None
    text: str  # the figure, or why there is none


@dataclass(frozen=True)
class MoreNumbers:
    """What a page or a call prints; `figures` holds the values by column and line."""

    table: str
    remarks: list[str] = field(default_factory=list)
    figures: dict = field(default_factory=dict)


def _cell(value: float | None, why: str, shown: str = "{:.2f}") -> _Cell:
    if value is None or not math.isfinite(value):
        return _Cell(None, f"{NOT_DEFINED}: {why}")
    # Adding 0.0 turns a rounded -0.0 into 0.0.
    return _Cell(value, shown.format(round(value, 2) + 0.0))


def _trade_cells(part: _Part, stops: bool) -> _Cell:
    """The mean trade in R, or in average losses when no trade of the run has a stop."""
    count = len(part.trades)
    if not count:
        return _cell(None, "no trade")
    found = numbers.expectancy(part.trades)
    if stops:
        return _cell(
            found["r"], "no trade with a stop", f"{{:.2f}}, {found['r_trades']} of {count}"
        )
    return _cell(found["average_losses"], "no losing trade", f"{{:.2f}}, {_many(count, 'trade')}")


def _many(count: int, thing: str) -> str:
    return f"{count} {thing}{'' if count == 1 else 's'}"


def _bar_cells(returns: np.ndarray) -> dict[str, _Cell]:
    """The numbers read from the bar returns and from the account they make."""
    if not len(returns):
        return dict.fromkeys((OMEGA, TAIL, ULCER, RECOVERY), _cell(None, "no bars"))
    # A leveraged run can owe more than it had; its account is gone at 0.
    equity = np.maximum(np.r_[1.0, np.cumprod(1.0 + returns)], 0.0)
    tail = "fewer than 20 returns" if len(returns) < 20 else "the 5th percentile is not a loss"
    return {
        OMEGA: _cell(numbers.omega(returns), "no losing bar"),
        TAIL: _cell(numbers.tail_ratio(returns), tail),
        ULCER: _cell(numbers.ulcer_index(equity) * 100, "", "{:.1f}%"),
        RECOVERY: _cell(numbers.recovery_factor(equity), "no fall"),
    }


def _capture_cells(part: _Part) -> dict[str, _Cell]:
    if part.market is None:
        return dict.fromkeys(CAPTURE.values(), _Cell(None, NO_BARS))
    if not len(part.returns):
        return dict.fromkeys(CAPTURE.values(), _cell(None, "no bars"))
    # The months of both must hold the same days: a script can start after the market's first bar.
    inside = part.market.index.to_series().between(part.returns.index[0], part.returns.index[-1])
    found = numbers.capture(part.returns, part.market[inside.to_numpy()])
    cells = {}
    for side, moved in (("up", "rose"), ("down", "fell")):
        months = found[f"{side}_months"]
        why = (
            "a month lost the whole account" if months else f"no month in which the market {moved}"
        )
        cells[CAPTURE[side]] = _cell(found[side], why, f"{{:.2f}}, {_many(months, 'month')}")
    return cells


def _sharpe_cells(returns: np.ndarray, per_year: float) -> dict[str, _Cell]:
    per_bar = sharpe_per_bar(returns)
    if len(returns) < 3:
        why = "fewer than 3 returns"
    elif per_bar is None:
        why = "returns that do not vary"
    elif not per_year > 0:
        why = "bars in a year not measured"
    else:
        fixed = numbers.lo_sharpe(returns, per_year)
        undone = "the bars after a move undo it"
        return {
            SHARPE: _cell(per_bar * math.sqrt(per_year), ""),
            CORRECTED: _cell(fixed, undone if per_year > 1 else "at most one bar in a year"),
        }
    return dict.fromkeys((SHARPE, CORRECTED), _cell(None, why))


def _parts(row: Mapping, result: Mapping, market: pd.Series | None) -> list[_Part]:
    """The whole run, then its earlier and its recent part when the row names the split day."""
    returns = pd.Series(result["returns"], index=result["ts"], dtype="float64")
    trades = list(result.get("trades") or [])
    whole = _Part("Whole run", returns, trades, market)
    day = (row.get("readings") or {}).get("alphaSplitDate")
    if not day:
        return [whole]
    cut = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC).timestamp()

    def side(name: str, recent: bool) -> _Part:
        return _Part(
            name,
            returns[(returns.index >= cut) == recent],
            [t for t in trades if (t["exit_ts"] >= cut) == recent],
            market,  # `_capture_cells` cuts it to the bars of the part
        )

    return [whole, side("Earlier part", False), side("Recent part", True)]


def _market(row: Mapping) -> pd.Series | None:
    """The market's own moves over the run's bars; None when those bars cannot be opened."""
    try:
        rec = load_run(row.get("run_index"))
    except (RecordedError, KeyError):
        # A row can lack the hash of its script or its bars; its page is written all the same.
        return None
    # The ledger's row of that number must be the row that was given.
    same = rec.row.get("result_sha256") == row.get("result_sha256")
    return market_by_bar(rec) if same else None


def _column(part: _Part, stops: bool, priced: bool, per_year: float) -> dict[str, _Cell]:
    returns = part.returns.to_numpy()
    trade = _trade_cells(part, stops) if priced else _Cell(None, NOT_ON_RECORD)
    return {
        IN_R if stops or not priced else IN_LOSSES: trade,
        **_bar_cells(returns),
        **_capture_cells(part),
        **_sharpe_cells(returns, per_year),
    }


def _drawn(parts: Sequence[_Part], columns: Sequence[dict[str, _Cell]]) -> tuple[str, list[str]]:
    """The table, and one sentence for each part with the numbers it alone does not have.

    A reason that all parts share stands once in the line itself, so it does not widen a column.
    """
    rows, shared = [["", *(part.name for part in parts)]], {}
    lacking: dict[str, dict[str, list[str]]] = {part.name: {} for part in parts}
    for place, label in enumerate(columns[0], start=1):
        cells = [column[label] for column in columns]
        if cells[0].value is None and len({cell.text for cell in cells}) == 1:
            shared[place] = cells[0].text
            rows.append([label, *[""] * len(parts)])
            continue
        rows.append([label, *(NOT_DEFINED if c.value is None else c.text for c in cells)])
        for part, cell in zip(parts, cells, strict=True):
            if cell.value is None:
                name = label.partition(" (")[0]
                lacking[part.name].setdefault(cell.text, []).append(name)
    width = max(len(row[0]) for row in rows)
    lines = text_table(rows).split("\n")
    for place, reason in shared.items():
        lines[place] = f"{lines[place].ljust(width)}  {reason}"
    remarks = [
        f"{part}: " + "; ".join(f"{', '.join(names)} {why}" for why, names in found.items()) + "."
        for part, found in lacking.items()
        if found
    ]
    return "\n".join(lines), remarks


def table_of(row: Mapping) -> MoreNumbers:
    """The extra numbers of the run in a ledger row, for its page and for `more_numbers`."""
    try:
        result = load_result(row.get("result_sha256") or "")
    except RunStoreError:
        return MoreNumbers("", [MISSING])
    if len(result.get("ts") or []) != len(result.get("returns") or []):
        # Without the time of each return no month and no part can be made.
        return MoreNumbers("", [MISSING])
    trades = result.get("trades") or []
    parts = _parts(row, result, _market(row))
    stops = any(t.get("stop") is not None for t in trades)
    priced = all(t.get("entry_price") is not None for t in trades)
    per_year = float(result.get("bars_per_year") or row.get("bars_per_year") or 0.0)
    columns = [_column(part, stops, priced, per_year) for part in parts]
    table, remarks = _drawn(parts, columns)
    if any(columns[0][label].value is not None for label in CAPTURE.values()):
        remarks.insert(0, CAPTURE_MEANS)
    if len(parts) == 1:
        remarks.append(NO_SPLIT)
    if row.get("kind") == "walkforward":
        remarks.append(BEST_SETTINGS)
    figures = {
        part.name: {
            "bars": len(part.returns),
            "trades": len(part.trades),
            **{label: cell.value for label, cell in column.items()},
        }
        for part, column in zip(parts, columns, strict=True)
    }
    return MoreNumbers(table, remarks, figures)


def more_numbers(run: int) -> Reading:
    """The call for `run_python`: what one trade of run `run` is worth, and its captures."""
    try:
        rec = load_run(run)
    except RecordedError as problem:
        return Reading(str(problem), {})
    found = table_of(rec.row)
    recorded = record_look(rec.row, "more_numbers", {})
    lines = [rec.headline(), found.table, *found.remarks, SURVIVORS, recorded]
    return Reading("\n".join(lines), found.figures)
