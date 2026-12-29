"""How far each trade went against the owner, and for them, before it ended.

Why it is built this way: a list of results hides the road to them. A stop is chosen from how far
good trades fell first, and a target from how far trades rose before they gave it back. Both are
read from the run's own stored bars and trades. A bar shows its high and low without their order,
so a bar counts only when the trade was open for all of it: from the entry bar, when the entry is
its open, to the bar before the exit. The exit counts as its price alone. These figures use bars
after the entry, so they describe finished trades and are never a signal. The call writes one ledger
row and adds no try, because it chooses nothing.

Prompt: "How far did my trades go against me before they worked?"
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alpha_terminal.account_cost import AccountCost, other_worst
from alpha_terminal.engine.held import held_trades
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Recorded,
    RecordedError,
    load_run,
    record_look,
)
from alpha_terminal.engine.run_series import equity_by_bar
from alpha_terminal.text import Reading, day, table

OPEN_TOLERANCE = 1e-9  # relative to the price
SHARES = (0.75, 0.9)
SHOWN = 5
SHOWN_BEST = 3


@dataclass(frozen=True)
class Excursion:
    """One trade: its worst and best point on the way, as shares of the entry price."""

    entry_ts: int
    exit_ts: int
    direction: str
    entry: float
    exit: float
    worst: float  # 0 or below, before costs
    best: float  # 0 or above, before costs
    pnl: float  # after costs, account currency
    pnl_pct: float  # after costs, percent of the entry value
    risk: float | None  # entry to stop, as a share of the entry price

    @property
    def result_r(self) -> float | None:
        return None if self.risk is None else self.pnl_pct / 100 / self.risk


def excursions(trades: Sequence[dict], candles: pd.DataFrame) -> list[Excursion]:
    """Each stored trade beside the bars it was open for."""
    place = {int(t): i for i, t in enumerate(candles["ts"])}
    opened, closed, high, low = (
        candles[name].to_numpy(dtype="float64") for name in ("open", "close", "high", "low")
    )
    found = []
    for t in trades:
        first, last = place[t["entry_ts"]], place[t["exit_ts"]]
        entry, leave = t["entry_price"], t["exit_price"]
        tops, floors = [entry, leave], [entry, leave]
        if last > first:
            at_open = abs(entry - opened[first]) <= OPEN_TOLERANCE * entry
            start = first if at_open else first + 1
            tops += [*high[start:last], closed[first]]
            floors += [*low[start:last], closed[first]]
        up, down = max(tops) / entry - 1, min(floors) / entry - 1
        long = t["direction"] == "long"
        stop = t.get("stop")
        found.append(
            Excursion(
                entry_ts=t["entry_ts"],
                exit_ts=t["exit_ts"],
                direction=t["direction"],
                entry=entry,
                exit=leave,
                worst=float(down if long else -up),
                best=float(up if long else -down),
                pnl=t["pnl"],
                pnl_pct=t["pnl_pct"],
                risk=None if stop is None else abs(entry - stop) / entry,
            )
        )
    return found


def kept_to(values: Sequence[float] | np.ndarray, share: float) -> float:
    """The value of a real trade that at least this share of the trades stayed at or below.

    A value between two trades, the usual quantile, can have fewer of them inside it.
    """
    return float(np.quantile(values, share, method="inverted_cdf"))


def _levels(points: np.ndarray) -> list[float]:
    return [float(np.median(points)), *(kept_to(points, share) for share in SHARES)]


def _pct(value: float) -> str:
    # Adding 0.0 turns a rounded -0.0 into 0.0.
    return f"{round(value * 100, 1) + 0.0:+.1f}%"


def _group_rows(name: str, group: Sequence[Excursion]) -> list[list[str]]:
    if not group:
        return [[name, "0", *[""] * (len(SHARES) + 1), ""]]
    # The deep end of a worst point is the low one, so its sign is turned before and after.
    down = [-level for level in _levels(np.array([-e.worst for e in group]))]
    up = _levels(np.array([e.best for e in group]))
    return [
        [f"{name}: worst point", str(len(group)), *map(_pct, down)],
        [f"{name}: best point", "", *map(_pct, up)],
    ]


def _trade_row(e: Excursion) -> list[str]:
    r = "" if e.result_r is None else f"{e.result_r:+.2f}R"
    result = f"{e.pnl_pct:+.1f}%"
    return [day(e.entry_ts), day(e.exit_ts), e.direction, _pct(e.worst), _pct(e.best), result, r]


def render(rec: Recorded, found: Sequence[Excursion], cost: AccountCost | None) -> str:
    head = [
        rec.headline(),
        f"{len(found)} trade{'' if len(found) == 1 else 's'}. Worst and best point: how far the "
        "price went against and for the trade while it was open, before costs.",
    ]
    groups = [["Trades that", "count", "middle", "3 in 4 within", "9 in 10 within"]]
    groups += _group_rows("gained", [e for e in found if e.pnl > 0])
    groups += _group_rows("lost", [e for e in found if e.pnl < 0])
    ranked = [found[i] for i in worst_first(found)]
    deep, top = ranked[:SHOWN], ranked[SHOWN:][::-1][:SHOWN_BEST]
    header = ["entry", "exit", "side", "worst", "best", "result", "in R"]
    lines = [*head, table([_even(r, 5) for r in groups])]
    lines += ["Worst results first:", table([header, *map(_trade_row, deep)])]
    if cost:
        lines.append(cost.say())
    if top:
        lines += ["Best results:", table([header, *map(_trade_row, top)])]
    without = sum(e.risk is None for e in found)
    if without:
        lines.append(
            f"Trades without a stop on record, so without R: {without}. "
            'To see R, let the script add "stop": <price> to each trade.'
        )
    lines.append(f"A bar does not show whether its high or its low came first. {SURVIVORS}")
    return "\n".join(lines)


def _even(cells: list[str], width: int) -> list[str]:
    return [*cells, *[""] * width][:width]


def trade_anatomy(run: int) -> Reading:
    """The call for `run_python`: worst and best point of each trade of a recorded run."""
    try:
        rec = load_run(run)
    except RecordedError as problem:
        return Reading(str(problem), {})
    trades = rec.result.get("trades") or []
    if not trades:
        return Reading(f"Run {run} made no trades.", {})
    if any(t.get("entry_price") is None or t.get("exit_price") is None for t in trades):
        sentence = f"Run {run} was recorded before trade prices were kept. Run the test again."
        return Reading(sentence, {})
    found = excursions(trades, rec.bars)
    held, _ = held_trades(rec.result, rec.cost_pct / 100)
    cost = other_worst(rec, held, equity_by_bar(rec))
    recorded = record_look(rec.row, "trade_anatomy", {})
    return Reading(f"{render(rec, found, cost)}\n{recorded}", {"trades": found})


def worst_first(found: Sequence[Excursion]) -> np.ndarray:
    """Positions of the trades from the largest loss up; a drawing never leaves the first out."""
    return np.argsort([e.pnl_pct for e in found], kind="stable")
