"""Which trades of a run were open while the company told its results.

For the question "Which trades of run 12 did I hold through earnings?". A price can jump on that
news past any stop, so the owner wants to see these trades apart from the others. This describes
the past: the moment at which the SEC took the filing counts (`accepted_at`), not the later one at
which a reader could act. A trade at a bar's open begins or ends at that open, any other price at
the end of its bar, because a daily bar does not say when a price inside it was paid. A report whose
time is not there leaves a trade open that it may lie in: that trade is in neither group.

It chooses nothing, so it writes one ledger row and adds no try.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_terminal.company.events import earnings_of
from alpha_terminal.company.filings import taken_between
from alpha_terminal.company.sec import CompanyError
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    RecordedError,
    load_run,
    raw_trades,
    record_look,
)
from alpha_terminal.text import Reading, day

LONGER = (
    "Trades held through a report are often the longer ones, so the two groups differ in more "
    "than the report."
)


def held_through(run: int) -> Reading:
    """The trades of run `run` with an earnings report inside them, beside those without one."""
    try:
        rec = load_run(run)
        raw, bars = raw_trades(rec)
        if not raw:
            return Reading(f"{rec.headline()}\nThis run made no trades.", {"trades": []})
        found, reports, times = earnings_of(rec.market[0])
    except (RecordedError, CompanyError) as error:
        return Reading(str(error), {"trades": []})
    known = int(datetime.combine(found.covered_from, datetime.min.time(), UTC).timestamp())
    timed = reports["accepted_at"].notna()
    taken = _seconds(reports.loc[timed, "accepted_at"])
    trades = _trades(raw, bars, taken, known, rec.cost_pct)
    _mark_unsure(trades, reports[~timed])
    inside = [t for t in trades if t["reports"]]
    outside = [t for t in trades if t["reports"] == 0]
    data = {
        "trades": trades,
        "reports_inside": sum(_any_inside(moment, inside) for moment in taken),
        "unknown": sum(t["start"] < known for t in trades),
        "unsure": sum(t["unsure"] for t in trades),
        "covered_from": found.covered_from.isoformat(),
        "held": _group(inside),
        "not_held": _group(outside),
    }
    lines = [rec.headline(), *_lines(data), *times]
    if rec.cost_pct > 0:
        lines.append("The commission of both sides is in these results.")
    lines += [record_look(rec.row, "held_through", {}), SURVIVORS]
    return Reading("\n".join(lines), data)


def _seconds(moments: pd.Series) -> np.ndarray:
    return np.array([moment.timestamp() for moment in moments], dtype=float)


def _mark_unsure(trades: list[dict], untimed: pd.DataFrame) -> None:
    """A trade without a report counts as unknown when one without a time may lie inside it."""
    earliest, latest = (_seconds(moments) for moments in taken_between(untimed))
    for trade in trades:
        may = bool(((latest > trade["start"]) & (earliest < trade["end"])).any())
        trade["unsure"] = trade["reports"] == 0 and may
        if trade["unsure"]:
            trade["reports"] = None


def _moments(trade: Trade, opens: dict[int, float], step: float) -> tuple[float, float]:
    """The entry and exit moment: the bar's start for a price at its open, else the bar's end."""

    def moment(ts: int, price: float) -> float:
        return ts if np.isclose(price, opens[ts], rtol=1e-9, atol=0) else ts + step

    return moment(trade.entry_ts, trade.entry_price), moment(trade.exit_ts, trade.exit_price)


def _result(trade: Trade, cost_pct: float) -> float:
    """The trade's gain in percent of its entry, after the commission of both sides."""
    sign = 1.0 if trade.direction == "long" else -1.0
    move = sign * (trade.exit_price - trade.entry_price)
    fees = cost_pct / 100 * (trade.entry_price + trade.exit_price)
    return (move - fees) / trade.entry_price * 100


def _trades(
    raw: list[Trade], bars: pd.DataFrame, taken: np.ndarray, known: int, cost_pct: float
) -> list[dict]:
    ts = bars["ts"].to_numpy(dtype=np.int64)
    opens = dict(zip(ts.tolist(), bars["open"].tolist(), strict=True))
    step = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0
    told = []
    for trade in raw:
        start, end = _moments(trade, opens, step)
        inside = int(((taken > start) & (taken < end)).sum())
        told.append(
            {
                "day": day(trade.entry_ts),
                "start": start,
                "end": end,
                "bars_held": trade.bars_held,
                "pct": _result(trade, cost_pct),
                # Before the first day of the list nobody looked, so nothing is known.
                "reports": inside if start >= known else None,
            }
        )
    return told


def _any_inside(moment: float, trades: list[dict]) -> bool:
    return any(t["start"] < moment < t["end"] for t in trades)


def _group(trades: list[dict]) -> dict:
    if not trades:
        return {"n": 0, "mean": None, "worst": None, "worst_day": None, "median_bars": None}
    worst = min(trades, key=lambda t: t["pct"])
    return {
        "n": len(trades),
        "mean": float(np.mean([t["pct"] for t in trades])),
        "worst": worst["pct"],
        "worst_day": worst["day"],
        "median_bars": float(np.median([t["bars_held"] for t in trades])),
    }


def _lines(data: dict) -> list[str]:
    held, other = data["held"], data["not_held"]
    lines = [
        f"Trades: {len(data['trades'])}. Held through a report: {held['n']}; not: {other['n']}. "
        f"Reports inside trades: {data['reports_inside']}.",
        _group_line("Held through a report", held),
        _group_line("Without a report", other),
    ]
    if held["n"] and other["n"]:
        lines.append(
            f"{LONGER} Median bars held: {held['median_bars']:g} and {other['median_bars']:g}."
        )
    if data["unknown"]:
        began = "trade began" if data["unknown"] == 1 else "trades began"
        lines.append(
            f"Unknown: {data['unknown']} {began} before {data['covered_from']}, the first day of "
            "the SEC's list that was read; they are in neither group."
        )
    if data["unsure"]:
        lines.append(
            f"Unknown: {data['unsure']} {'trade' if data['unsure'] == 1 else 'trades'} may have "
            "held a report whose time was not read; also in neither group."
        )
    return lines


def _group_line(name: str, group: dict) -> str:
    if not group["n"]:
        return f"{name}: no trade."
    return (
        f"{name}: mean {group['mean']:+.2f}% a trade, worst {group['worst']:+.2f}% "
        f"(entered {group['worst_day']})."
    )
