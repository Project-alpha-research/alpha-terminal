"""Our accounting of the trades: sizing, costs, the equity curve, leverage and fills.

It is their `_account` (lse_terminal/backtest/runner.py) with the changes the owner asked for, and
it is a copy because their method cannot be told to order events differently. Their order puts
every exit before every entry on one bar, so a trade that enters and exits on the same bar was
closed before it was sized and booked a quantity and a result of 0. Here the order on one bar is:
the exits of trades entered earlier (the freed cash is reusable, as theirs), then the entries,
then the exits of the same-bar trades.

Nothing here refuses a result. A fill outside its bar's low to high, or a position above the
equity, is counted and reported; the trade is booked as the script gave it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_terminal.engine.state import note

# A whole-account position sits just above 1 times equity once it has paid its entry cost; that is
# not borrowing, so the flag waits for 2 percent above equity. The maximum is still reported as
# measured.
LEVERAGE_TOLERANCE = 0.02
FILL_TOLERANCE = 1e-9  # relative to the price


@dataclass(frozen=True)
class Account:
    equity_curve: list[list[float]]
    final_equity: float
    bars_in_market: int
    same_bar_trades: int
    gross_leverage_max: float
    gross_leverage_bar: int | None  # bar index of the maximum
    cost_total: float  # all commission paid, both sides


def _bars(trade: Trade) -> tuple[int, int]:
    # The bar indexes ride on the trade (set by their `_normalize`); they are not in its shape.
    return trade._entry_i, trade._exit_i  # type: ignore[attr-defined]


def _events(trades: list[Trade]) -> list[tuple[int, int, int]]:
    """(bar, phase, trade number): 0 exit of an earlier entry, 1 entry, 2 same-bar exit."""
    events = []
    for k, trade in enumerate(trades):
        entry_i, exit_i = _bars(trade)
        events.append((entry_i, 1, k))
        events.append((exit_i, 2 if exit_i == entry_i else 0, k))
    events.sort(key=lambda e: (e[0], e[1]))
    return events


def _book(trades: list[Trade], capital: float, side_rate: float, n: int):
    """Walk the events once: size each entry, close each exit, charge both sides' fees."""
    realized = np.zeros(n + 1, dtype="float64")  # cash change booked on each bar
    sized: dict[int, float] = {}
    cash, committed, cost_total = capital, 0.0, 0.0
    for bar, phase, k in _events(trades):
        t = trades[k]
        if phase == 1:
            free = max(0.0, cash - committed)
            qty = free / t.entry_price if math.isnan(t.qty) else t.qty  # read once, here
            sized[k] = qty if math.isfinite(qty) and qty > 0 else 0.0
            notional = t.entry_price * sized[k]
            committed += notional
            fee = notional * side_rate
            cash -= fee
            realized[bar] -= fee
            cost_total += fee
            continue
        qty = sized.get(k, 0.0)
        move = (
            t.exit_price - t.entry_price if t.direction == "long" else t.entry_price - t.exit_price
        )
        gross = move * qty
        fee = t.exit_price * qty * side_rate
        entry_fee = t.entry_price * qty * side_rate
        notional = t.entry_price * qty
        cash += gross - fee
        realized[bar] += gross - fee
        cost_total += fee
        committed -= notional
        t.qty = float(qty)
        t.pnl = float(gross - fee - entry_fee)
        t.pnl_pct = float(t.pnl / notional * 100.0) if notional else 0.0
    return realized, sized, cost_total


def _curve(trades, sized, realized, df, capital):
    """Equity per bar: realized cash so far plus every open position marked to the bar's close,
    because a drawdown measured only at exits understates what the account went through."""
    n = len(df)
    ts = df["ts"].to_numpy(dtype="int64")
    close = df["close"].to_numpy(dtype="float64")
    unreal = np.zeros(n, dtype="float64")
    exposure = np.zeros(n, dtype="float64")
    held = np.zeros(n, dtype=bool)
    for k, t in enumerate(trades):
        entry_i, exit_i = _bars(t)
        qty = sized.get(k, 0.0)
        if exit_i == entry_i:
            exposure[entry_i] += qty * t.entry_price
            continue
        span = slice(entry_i, exit_i)
        sign = 1.0 if t.direction == "long" else -1.0
        unreal[span] += sign * (close[span] - t.entry_price) * qty
        exposure[span] += qty * close[span]
        held[span] = True
    # Added bar by bar from the capital, in their order, so the sums equal theirs to the last digit.
    running = np.cumsum(np.r_[capital, realized[:n]])[1:]
    equity = running + unreal
    curve = [[int(ts[i]), float(equity[i])] for i in range(n)]
    return curve, equity, exposure, int(held.sum()), float(running[-1])


def _leverage(equity: np.ndarray, exposure: np.ndarray) -> tuple[float, int | None]:
    """The largest exposure over equity, leaving out the bars with equity at or below 0."""
    alive = equity > 0
    if not alive.any():
        return 0.0, None
    ratio = np.where(alive, exposure / np.where(alive, equity, 1.0), 0.0)
    bar = int(ratio.argmax())
    return (float(ratio[bar]), bar) if ratio[bar] > 0 else (0.0, None)


def account(trades: list[Trade], df: pd.DataFrame, capital: float, side_rate: float) -> Account:
    """Size the trades, charge the cost, build the equity curve, measure the leverage.

    The default size is the whole free cash at the entry, compounding trade to trade; an explicit
    `qty` overrides it. Overlapping trades are sized off the cash free at their own entry, so the
    account is never spent twice.
    """
    realized, sized, cost_total = _book(trades, capital, side_rate, len(df))
    curve, equity, exposure, in_market, final = _curve(trades, sized, realized, df, capital)
    lev_max, lev_bar = _leverage(equity, exposure)
    same_bar = sum(1 for t in trades if _bars(t)[0] == _bars(t)[1])
    return Account(curve, final, in_market, same_bar, lev_max, lev_bar, float(cost_total))


def _minute(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d %H:%M")


def check_fills(trades: list[Trade], df: pd.DataFrame) -> int:
    """Count the entry and exit fills outside their bar's low to high, and say so once.

    A fill outside could not have happened in the market. The trade is still booked as given
    (nothing blocks a result); the count and a plain sentence on the result carry the problem.
    """
    low = df["low"].to_numpy(dtype="float64")
    high = df["high"].to_numpy(dtype="float64")
    open_ = df["open"].to_numpy(dtype="float64")
    ts = df["ts"].to_numpy(dtype="int64")
    count, first = 0, None
    for t in trades:
        entry_i, exit_i = _bars(t)
        for bar, price in ((entry_i, t.entry_price), (exit_i, t.exit_price)):
            slack = FILL_TOLERANCE * abs(price)
            if low[bar] - slack <= price <= high[bar] + slack:
                continue
            count += 1
            first = first or (bar, price)
    if first is not None:
        bar, price = first
        sentence = (
            f"{count} fill(s) lie outside their bar's low to high, the first at {price!r} "
            f"on bar {bar} ({_minute(ts[bar])} UTC), outside {float(low[bar])!r} to "
            f"{float(high[bar])!r}. Such fills could not have happened, so this run's "
            "numbers are not reliable."
        )
        if not low[bar] <= open_[bar] <= high[bar]:
            sentence += " That bar's own open is outside its low to high: check the data."
        note(sentence)
    return count


def account_readings(acct: Account, fills_outside: int) -> dict:
    """The flat readings of one run's accounting; the leverage note is added here."""
    flagged = acct.gross_leverage_max > 1 + LEVERAGE_TOLERANCE
    if flagged and acct.gross_leverage_bar is not None:
        day = datetime.fromtimestamp(acct.equity_curve[acct.gross_leverage_bar][0], UTC)
        note(
            f"Gross exposure reached {acct.gross_leverage_max:.2f} times equity on "
            f"{day:%Y-%m-%d}: the account held positions above its equity."
        )
    return {
        "alphaSameBarTrades": acct.same_bar_trades,
        "alphaGrossLeverageMax": acct.gross_leverage_max,
        "alphaLeverageFlag": 1 if flagged else 0,
        "alphaFillsOutsideBar": fills_outside,
    }
