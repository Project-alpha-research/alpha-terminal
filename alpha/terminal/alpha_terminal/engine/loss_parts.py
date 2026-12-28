"""What six possible causes can account for in one losing stretch of a run.

Why it is built this way: a loss has many stories, and a story is cheap. So each cause gets a figure
on the same scale: how much smaller the loss would have been without it. The causes overlap (a
market fall also makes trades lose), so the shares do not add to 1, and a day flagged as a possible
data fault is taken out of the market's and the trades' share, because the other causes mean nothing
on a wrong price. When no share stands out, the answer is that the cause is not settled.
Everything here looks back on a finished run; none of it is a signal.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from alpha_terminal.engine.montecarlo import mean_block
from alpha_terminal.engine.recorded import Recorded, RecordedError
from alpha_terminal.engine.run_series import (
    equity_by_bar,
    exposure_by_bar,
    market_by_bar,
    returns_by_bar,
)
from alpha_terminal.text import cut, day
from alpha_validation.bootstrap import stationary_bootstrap_indices
from alpha_validation.metrics import drawdown_episodes

WORST_TRADES = 3
HALF = 0.5
CLOSE = 0.10  # two shares nearer than this are not told apart
DRAWS = 1000
DAY = 86400
_CHUNK = 100  # redrawn histories held at once


@dataclass(frozen=True)
class Stretch:
    """The losing bars, by epoch seconds: after the close of `start`, up to the close of `end`."""

    start: int
    end: int

    def holds(self, ts: np.ndarray) -> np.ndarray:
        return (ts > self.start) & (ts <= self.end)


@dataclass(frozen=True)
class Part:
    """What one trade added to the run's return inside a stretch, before costs, and its costs."""

    trade: dict
    moved: float  # share of the account; below 0 is a loss
    paid: float  # commission inside the stretch, share of the account


def deepest_fall(equity: pd.Series) -> Stretch | None:
    """From the last peak to the lowest point of the run's largest fall."""
    found = drawdown_episodes(equity.to_numpy(), top=1)
    if not found:
        return None
    at = equity.index
    return Stretch(int(at[found[0].peak_index]), int(at[found[0].trough_index]))


def midnight(given: object) -> int:
    try:
        found = date.fromisoformat(str(given))
    except ValueError:
        raise RecordedError(f"Write each day as YYYY-MM-DD, not {cut(given, 40)}.") from None
    return int(datetime(found.year, found.month, found.day, tzinfo=UTC).timestamp())


def pick_stretch(who: str, equity: pd.Series, start: object, end: object) -> Stretch:
    """The bars asked for, or the deepest fall; RecordedError when `who` did not lose there."""
    fall = deepest_fall(equity)
    if start is None and end is None:
        if fall is None:
            raise RecordedError(f"{who} never closed below an earlier high: no loss to explain.")
        return fall
    ts = equity.index.to_numpy()
    first = int(ts[0]) if start is None else midnight(start)
    last = int(ts[-1]) if end is None else midnight(end)
    if None not in (start, end) and last < first:
        raise RecordedError(f"The end {day(last)} is before the start {day(first)}. Swap them.")
    before = max(int(np.searchsorted(ts, first)) - 1, 0)
    until = int(np.searchsorted(ts, last + DAY)) - 1
    if until <= before:
        raise RecordedError(
            f"{who} has no return from {day(first)} to {day(last)}. "
            f"Its bars go from {day(ts[0])} to {day(ts[-1])}."
        )
    made = equity.iloc[until] / equity.iloc[before] - 1
    if made > -1e-12:
        said = f"gained {made:.1%}" if made > 1e-12 else "neither gained nor lost"
        deepest = (
            f"Its deepest fall was from {day(fall.start)} to {day(fall.end)}."
            if fall
            else "It never closed below an earlier high."
        )
        raise RecordedError(f"{who} {said} in these days. {deepest}")
    return Stretch(int(ts[before]), int(ts[until]))


def trades_inside(
    rec: Recorded, stretch: Stretch | None = None, fault_days: Collection[int] = ()
) -> list[Part]:
    """Each trade that was open in the stretch, with what it moved there; `None` is the whole run.

    A trade that began earlier or ended later counts for its bars inside only. Over all trades,
    `moved` less `paid` adds up to the run's own returns in the stretch, so nothing is left over.
    """
    equity = equity_by_bar(rec)
    close = rec.bars.set_index(rec.bars["ts"].to_numpy())["close"].reindex(equity.index).to_numpy()
    ts, before = equity.index.to_numpy(), equity.to_numpy()
    place = {int(t): i for i, t in enumerate(ts)}
    counted = np.arange(len(ts)) > 0
    if stretch is not None:
        counted &= stretch.holds(ts)
    fault = np.isin(ts, list(fault_days))
    found = []
    for t in rec.result["trades"]:
        first, last = place[t["entry_ts"]], place[t["exit_ts"]]
        bars = np.arange(first, last + 1)
        inside = counted[bars]
        if not inside.any():
            continue
        # The marks: the entry price, the close of each bar held to its end, the exit price.
        marks = np.r_[t["entry_price"], close[first:last], t["exit_price"]]
        sign = 1.0 if t["direction"] == "long" else -1.0
        account = before[np.maximum(bars - 1, 0)]
        steps = sign * t["qty"] * np.diff(marks) / account
        fee = np.zeros(len(bars))
        fee[0] += t["entry_price"]
        fee[-1] += t["exit_price"]
        fee *= t["qty"] * rec.cost_pct / 100 / account
        found.append(Part(t, float(steps[inside & ~fault[bars]].sum()), float(fee[inside].sum())))
    return found


def _beyond_usual(parts: Sequence[Part], whole: Sequence[Part]) -> float:
    """What the worst trades lost above a usual losing trade of this run (the middle one)."""
    usual = [-p.moved for p in whole if p.moved < 0]
    if not usual:
        return 0.0
    middle = float(np.median(usual))
    worst = sorted(-p.moved for p in parts)[-WORST_TRADES:]
    return sum(max(0.0, loss - middle) for loss in worst)


def shares(
    rec: Recorded,
    stretch: Stretch,
    *,
    fault_days: Collection[int] = (),
    release_days: Collection[int] = (),
) -> dict[str, float]:
    """The share of the stretch's loss that would be gone without each cause; 0 for none."""
    returns = returns_by_bar(rec)
    ts, own = returns.index.to_numpy(), returns.to_numpy()
    inside = stretch.holds(ts)
    lost = -float(own[inside].sum())
    if not lost > 0:
        raise ValueError("The run did not lose in this stretch.")
    fault, release = np.isin(ts, list(fault_days)), np.isin(ts, list(release_days))
    market = market_by_bar(rec).reindex(ts).fillna(0.0).to_numpy()
    # The usual size of a move is a median, so one spike does not count as a wild stretch.
    calm = float(np.median(np.abs(market[~inside]))) if (~inside).any() else 0.0
    now = float(np.median(np.abs(market[inside])))
    parts = trades_inside(rec, stretch, fault_days)
    found = {
        "data": -float(own[inside & fault].sum()) / lost,
        "market": -float(exposure_by_bar(rec).mean()) * float(market[inside & ~fault].sum()) / lost,
        "trades": _beyond_usual(parts, trades_inside(rec, None, fault_days)) / lost,
        "releases": -float(own[inside & release].sum()) / lost - float(release[inside].mean()),
        "costs": sum(p.paid for p in parts) / lost,
        "volatility": 1 - calm / now if now > calm > 0 else 0.0,
    }
    return {name: max(0.0, float(value)) for name, value in found.items()}


def first_cause(found: dict[str, float]) -> str | None:
    """The cause with the largest share, or `None` when none is above half or two are close."""
    ranked = sorted(found.items(), key=lambda item: -item[1])
    (name, top), (_, second) = ranked[:2]
    return name if top >= HALF and top - second >= CLOSE else None


def how_common(returns: np.ndarray, depth: float, seed: int, *, length: int | None = None) -> float:
    """The share of redrawn histories that fell `depth` (0.2 is 20%) from an earlier high.

    A redrawn history is as long as `returns`, or `length` bars.
    """
    rng = np.random.default_rng(seed)
    n, count = len(returns), 0
    for _ in range(DRAWS // _CHUNK):
        rows = stationary_bootstrap_indices(
            n, mean_block=mean_block(n), n_resamples=_CHUNK, rng=rng, length=length
        )
        equity = np.cumprod(1.0 + returns[rows], axis=1)
        peak = np.maximum.accumulate(np.maximum(equity, 1.0), axis=1)
        count += int(((1 - equity / peak).max(axis=1) >= depth - 1e-12).sum())
    return count / DRAWS
