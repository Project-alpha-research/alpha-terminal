"""The same trades with five position-size rules, each scaled to the same average size.

Example prompt: "Would another position size have made run 12 calmer?"

Does a size rule help, or does it only take more risk? The trades of the run are kept: same dates,
prices and cost. Only the size at the entry changes, and it stays while the trade is open.

Why it is built this way: a rule that simply holds more would look better or worse for that reason
alone, so the weights of each rule are scaled until all rules hold the same share of the account on
average. That scaling uses the whole period, so it is for comparison only and the text says so.
Each weight itself is known at the entry: from bars up to the one before it, from the stop that the
script gave the trade, or from trades that were closed by then. A trade counts as closed when it
left on an earlier bar, or at the open of the entry's own bar.

Dividends and interest on cash are left out of every row, because a size here follows the profits
that prices made.

The owner may keep the best row, so each row that differs from the run is one try.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_patterns.series import atr
from alpha_terminal.chart_bars import read_bars
from alpha_terminal.engine.accounting import Account, account
from alpha_terminal.engine.benchmarks import INCOME_COLUMNS
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    RecordedError,
    load_run,
    raw_trades,
    record_look,
    sizes_used,
)
from alpha_terminal.engine.state import call
from alpha_terminal.engine.stats import curve_figures
from alpha_terminal.engine.walkforward import returns_of, sharpe
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.text import Reading, table

RULES = (
    "same share",
    "equal loss at a stop",
    "steady risk",
    "smaller in a fall",
    "larger after a gain",
)
FEWEST = 3
RETURNS_BEFORE = 20
BARS_BEFORE = RETURNS_BEFORE + 1  # 20 close-to-close returns need 21 closes
STOP_RANGES = 2
FALL, FALL_WEIGHT = 0.10, 0.5
GAIN_WEIGHT = 1.5
SAME_PRICE = 1e-9  # relative
NOTHING = 1e-9  # a size that only rounding left, while other trades held the whole account
# Equal closes leave a deviation of 0; a constant growth leaves one of about 1e-17 by rounding.
STILL = 1e-12

HOW = (
    f"Steady risk: less when the last {RETURNS_BEFORE} bars moved more (a volatility target). "
    f"Smaller in a fall: half while the closed account is more than {FALL:.0%} below its "
    f"highest value. Larger after a gain: {GAIN_WEIGHT} times when the last closed trade gained "
    "after costs."
)
SCALED = (
    "For comparison only: the scaling uses the whole period, so nobody could have known it at the "
    "start."
)
OWN_SIZES = (
    "The script chose its own sizes. The row same share replaces them, so it is not the run itself."
)
OVERLAP = (
    "Trades overlap, or one starts on the bar where another leaves. The size uses closed profits "
    "only. Trades held together can be worth more than the account, which needs borrowed money."
)
NO_FREE_MONEY = (
    "The run sized those trades with the cash it had free then, so the row same share is not the "
    "run itself."
)
NO_INCOME = "Dividends and interest are left out of every row."
BORROWED = "Sizes above 1.00 need borrowed money; its interest is not counted."
CHOICE = "Picking the best of these rows is a choice made after seeing them."


@dataclass(frozen=True)
class Sized:
    weights: np.ndarray  # one for each trade, known at its entry
    sizes: np.ndarray  # the weights at the same average size: the share of the closed equity


@dataclass
class _Closed:
    """The account as it stands on the trades that are closed so far."""

    equity: float
    highest: float
    gained: bool = False  # the last closed trade, after costs
    all_closed: bool = True  # no earlier trade is still open

    def add(self, profit: float, gained: bool) -> None:
        self.equity += profit
        self.highest = max(self.highest, self.equity)
        self.gained = gained


def _own_stop(trade: Trade) -> float | None:
    return getattr(trade, "_stop", None)


def _carry_stops(trades: Sequence[Trade], stored: Sequence[Mapping]) -> None:
    """Give each trade of the script the stop that the run stored for it.

    Both lists stand in the order of the entries. A script that draws at random can make other
    trades this time; such a trade gets no stop, for the stored one belongs to another trade.
    """
    for trade, kept in zip(trades, stored, strict=False):
        same = (trade.entry_ts, trade.direction, trade.entry_price)
        if same == (kept["entry_ts"], kept["direction"], kept.get("entry_price")):
            trade._stop = kept.get("stop")


def _bar_weights(trades: Sequence[Trade], bars: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The weights of the stop rule and of steady risk; nan where a trade has none.

    A trade with a stop of its own takes the distance to it. All else reads bars up to the one
    before the entry. Raises `ValueError` when the bars hold a price that no market can have.
    """
    held = read_bars(bars if "volume" in bars else bars.assign(volume=0.0), "Position sizes")
    stop, steady = np.full(len(trades), np.nan), np.full(len(trades), np.nan)
    if held is None:
        return stop, steady
    ranges, close = atr(held), bars["close"].to_numpy("float64")
    for k, trade in enumerate(trades):
        entry = trade._entry_i
        if entry < BARS_BEFORE:
            continue
        before = close[entry - BARS_BEFORE : entry]
        last, wide = before[-1], ranges[entry - 1]
        spread = float(np.std(np.diff(before) / before[:-1], ddof=1))
        if spread > STILL and wide > 0:
            own = _own_stop(trade)
            stop[k] = (
                last / (STOP_RANGES * wide)
                if own is None
                else trade.entry_price / abs(trade.entry_price - own)
            )
            steady[k] = 1 / spread
    return stop, steady


def _walk(
    trades: Sequence[Trade],
    bars: pd.DataFrame,
    capital: float,
    rate: float,
    size: Callable[[int, _Closed], float],
) -> list[float]:
    """The closed equity just before each entry, when trade k holds `size(k, account)` of it."""
    opens = bars["open"].to_numpy("float64")
    nets = [_net(trade, rate) for trade in trades]
    now, before, profits = _Closed(capital, capital), [], []

    def leaves(k: int) -> tuple[int, bool, int]:
        trade = trades[k]
        at_open = math.isclose(trade.exit_price, opens[trade._exit_i], rel_tol=SAME_PRICE)
        return trade._exit_i, not at_open, k

    waiting = sorted(map(leaves, range(len(trades))))
    done = 0
    for k, trade in enumerate(trades):
        while done < k:
            bar, after_open, j = waiting[done]
            # A trade later in the list can leave first only on this same bar; it waits its turn.
            if (bar, after_open) > (trade._entry_i, False) or j >= k:
                break
            now.add(profits[j], nets[j] > 0)
            done += 1
        now.all_closed = done == k
        before.append(now.equity)
        profits.append(size(k, now) * max(0.0, now.equity) * nets[k])
    return before


def _net(trade: Trade, rate: float) -> float:
    """What the trade makes of one unit of money in it, after the cost of both sides."""
    ratio = trade.exit_price / trade.entry_price
    return (ratio - 1 if trade.direction == "long" else 1 - ratio) - rate * (1 + ratio)


def size_rules(
    trades: Sequence[Trade], bars: pd.DataFrame, *, share: float, capital: float, rate: float
) -> dict[str, Sized]:
    """The weight and the size of each trade under each rule; `rate` is the cost a side.

    `trades` stand in the order of their entries, as the engine gives them, and each has the bars
    before it that the rules need.
    """
    stop, steady = _bar_weights(trades, bars)
    held = np.array([max(1, trade.bars_held) for trade in trades], dtype="float64")

    def on_path(weight: Callable[[_Closed], float]) -> np.ndarray:
        found: list[float] = []

        def size(_: int, now: _Closed) -> float:
            found.append(weight(now))
            return found[-1] * share

        _walk(trades, bars, capital, rate, size)
        return np.array(found)

    weights = (
        np.ones(len(trades)),
        stop,
        steady,
        on_path(lambda now: FALL_WEIGHT if now.equity < (1 - FALL) * now.highest else 1.0),
        on_path(lambda now: GAIN_WEIGHT if now.gained else 1.0),
    )
    return {
        rule: Sized(w, w * share * held.sum() / (held * w).sum())
        for rule, w in zip(RULES, weights, strict=True)
    }


def book(
    trades: Sequence[Trade], bars: pd.DataFrame, sized: Sized, *, capital: float, rate: float
) -> Account:
    """The trades through the engine's accounting, each with its size of the closed equity."""
    closed = _walk(trades, bars, capital, rate, lambda k, _: float(sized.sizes[k]))
    copies = [copy.copy(trade) for trade in trades]
    for trade, size, equity in zip(copies, sized.sizes, closed, strict=True):
        trade.qty = float(size) * max(0.0, equity) / trade.entry_price
    return account(copies, bars, capital, rate)


def _overlap(trades: Sequence[Trade], bars: pd.DataFrame) -> bool:
    """Whether an earlier trade is not closed yet at some entry."""
    seen: list[bool] = []

    def size(_: int, now: _Closed) -> float:
        seen.append(now.all_closed)
        return 0.0

    _walk(trades, bars, 1.0, 0.0, size)
    return not all(seen)


def _row(rule: str, sized: Sized, booked: Account, capital: float) -> dict:
    returns = returns_of(np.array([equity for _, equity in booked.equity_curve]))
    varies = len(returns) > 1 and float(np.ptp(returns)) > 0
    year, yearly_sharpe, fall = curve_figures(booked.equity_curve, capital, booked.final_equity)
    return {
        "rule": rule,
        "year_pct": year,
        "sharpe": yearly_sharpe if varies else None,
        "per_bar_sharpe": sharpe(returns) if varies else None,
        "worst_fall_pct": fall,
        "largest_size": float(sized.sizes.max()),
    }


def _table(rows: Sequence[dict]) -> str:
    cells = [["size rule", "a year", "Sharpe", "worst fall", "largest size"]]
    for row in rows:
        shown = NOT_DEFINED if row["sharpe"] is None else f"{row['sharpe']:.2f}"
        fall, largest = f"{row['worst_fall_pct']:.2f}%", f"{row['largest_size']:.2f}"
        cells.append([row["rule"], f"{row['year_pct']:.2f}%", shown, fall, largest])
    return table(cells)


def _stop_line(own: int, total: int) -> str:
    assumed = f"a stop at {STOP_RANGES} average ranges is assumed."
    if not own:
        return f"Equal loss at a stop: the run keeps no stop, so {assumed}"
    line = f"Equal loss at a stop: {own} of {total} trades have a stop of their own"
    return f"{line}." if own == total else f"{line}; for the others {assumed}"


def _left_line(left: int) -> str:
    is_are = "trade is" if left == 1 else "trades are"
    return (
        f"{left} {is_are} left out of every row: fewer than {BARS_BEFORE} bars before the entry, "
        "or prices that did not move there."
    )


def compare_sizes(run: int) -> Reading:
    """The trades of run `run` with five size rules, each at the run's own average size."""
    try:
        rec = load_run(run)
        every, bars = raw_trades(rec)
        _carry_stops(every, rec.result["trades"])
        weights = _bar_weights(every, bars)
    except (RecordedError, ValueError) as error:  # ValueError: a price that `read_bars` refuses
        return Reading(str(error), {})
    trades = [t for t, *w in zip(every, *weights, strict=True) if np.isfinite(w).all()]
    left = len(every) - len(trades)
    # The sizes below follow price profits only, so income on the bars would book other shares.
    prices = bars.drop(columns=[name for name in INCOME_COLUMNS if name in bars])
    if len(trades) < FEWEST:
        return Reading(
            f"Run {run} has {len(trades)} trades with {BARS_BEFORE} bars of moving prices before "
            f"them, and comparing sizes needs at least {FEWEST}.",
            {},
        )
    known = sizes_used(rec.result)
    known = known[known > NOTHING]  # also drops nan: a trade of exactly no profit shows no size
    share = float(np.median(known)) if len(known) else 1.0
    terms = {"capital": rec.capital, "rate": rec.cost_pct / 100}
    with call("look"):
        rows = [
            _row(rule, sized, book(trades, prices, sized, **terms), rec.capital)
            for rule, sized in size_rules(trades, prices, share=share, **terms).items()
        ]
    own_stops = sum(_own_stop(trade) is not None for trade in trades)
    own_sizes = any(not math.isnan(trade.qty) for trade in every)
    overlap = _overlap(trades, bars)
    # A run without sizes of its own holds the same share itself (one with income does so on prices
    # alone, which `long_test` has shown), so that row is no new try. When its trades overlap
    # it had no free money for some of them, and then the row is another test.
    tried = rows if own_sizes or overlap else rows[1:]
    sharpes = [r["per_bar_sharpe"] for r in tried if r["per_bar_sharpe"] is not None]
    recorded = record_look(rec.row, "compare_sizes", {}, variants=len(tried), sharpes=sharpes)
    lines = [
        rec.headline(),
        f"The same {len(trades)} trades with other sizes. Each row holds {share:.2f} of the "
        "account on average, weighted by the bars held:",
        _table(rows),
        *([NO_INCOME] if len(prices.columns) < len(bars.columns) else []),
        f"{_stop_line(own_stops, len(trades))} {HOW}",
        SCALED,
        *([_left_line(left)] if left else []),
        *([BORROWED] if any(r["largest_size"] > 1 + SAME_PRICE for r in rows) else []),
        *([OVERLAP] if overlap else []),
        *([OWN_SIZES] if own_sizes else []),
        *([NO_FREE_MONEY] if overlap and not own_sizes else []),
        CHOICE,
        recorded,
        SURVIVORS,
    ]
    data = {"rows": rows, "share": share, "trades": len(trades), "left_out": left}
    data["own_stops"] = own_stops
    return Reading("\n".join(lines), data)
