"""The trades of a run on a small account: whole shares, a smallest fee, and typed rates.

A backtest trades 100,000 with parts of a share and a fee in percent. A small account buys whole
shares and often pays the smallest fee of its broker, so the same trades leave another amount.

Why it is built this way: each trade keeps its share of the account. That share is read from the
run's own booking (value of the position over the closed equity just before its entry), and the
trades are then walked once more with the small account. The walk is written here because the
engine's accounting has no whole shares and no smallest fee. The order on one bar is the engine's:
the exits of trades entered earlier, then the entries, then the exits of trades entered on that bar.

Sizes use only what is closed at the entry, and the volume reading only the bars before it, so
nothing looks ahead. Interest, currency and tax are counted only when the owner types a rate:
an assumed rate would look like a fact about the owner's broker.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from numbers import Real

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_terminal.engine.accounting import account as book
from alpha_terminal.engine.late import MOVES
from alpha_terminal.engine.stats import annual_return, measured_bars_per_year
from alpha_terminal.sizing.fees import order_fee
from alpha_terminal.text import table as text_table

ROUNDING = 1e-9  # 999.9999999999991 shares are 1,000; a share of the account this small is none
VOLUME_BARS = 20
INCOME = ("dividend", "cash_rate")
_EXIT, _ENTRY, _SAME_BAR_EXIT = 0, 1, 2


@dataclass(frozen=True)
class Terms:
    """What the owner typed; a rate of None was not typed and is not counted."""

    account: float | None = None
    fee_per_share: float | None = None
    min_fee: float = 0.0
    when: str = "tested"
    financing_pct: float | None = None
    tax_pct: float | None = None
    fx_pct: float | None = None

    def problem(self) -> str:
        """The first wrong value as a sentence that names the allowed ones; empty when all fit."""
        if self.account is not None and not (_number(self.account) and self.account > 0):
            return "account must be a number above 0, for example account=5000."
        for name in ("fee_per_share", "min_fee", "financing_pct", "tax_pct", "fx_pct"):
            value = getattr(self, name)
            left_out = value is None and name != "min_fee"
            if not left_out and not (_number(value) and value >= 0):
                return (
                    f"{name} must be a number of 0 or more; leave it out when you do not know it."
                )
        if self.when not in ("tested", *MOVES):
            return "when must be one of tested, next_open, next_close or day_late."
        return ""

    def typed(self) -> dict:
        """The values that differ from the defaults, for the ledger row."""
        pairs = ((f.name, getattr(self, f.name), f.default) for f in fields(self))
        return {name: value for name, value, default in pairs if value != default}

    @property
    def rated(self) -> bool:
        return any(v is not None for v in (self.financing_pct, self.tax_pct, self.fx_pct))


def _number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _events(trades: Sequence[Trade]) -> list[tuple[int, int, int]]:
    """(bar, phase, trade number) in the order in which the engine books them."""
    events = []
    for k, trade in enumerate(trades):
        opened, left = trade._entry_i, trade._exit_i
        events += [(opened, _ENTRY, k), (left, _SAME_BAR_EXIT if left == opened else _EXIT, k)]
    return sorted(events, key=lambda event: event[:2])


def shares_of_account(
    booked: Sequence[Trade], capital: float
) -> tuple[list[float], set[int], bool]:
    """Each trade's value over the closed equity just before its entry, the numbers of the trades
    for which the run borrowed, and whether any overlap.

    A trade is borrowed when the open positions with it are worth more than that closed equity.
    This is read from the run, because a fee on the small account can look the same there.
    """
    shares, borrowed, overlap = [0.0] * len(booked), set(), False
    closed, committed, held = capital, 0.0, 0
    for _, phase, k in _events(booked):
        value = booked[k].qty * booked[k].entry_price
        if phase != _ENTRY:
            closed += booked[k].pnl
            committed -= value
            held -= 1
            continue
        overlap |= held > 0
        held += 1
        committed += value
        if committed > closed * (1 + ROUNDING):
            borrowed.add(k)
        if closed > 0:
            shares[k] = value / closed
    return shares, borrowed, overlap


@dataclass
class _Walk:
    """One walk through the trades with the small account; `charged` adds interest and currency."""

    terms: Terms
    pct: float  # the run's own cost, used when no fee a share is typed
    whole: bool
    borrowed: set[int]  # numbers of the trades for which the run itself borrowed
    charged: bool = False
    made: list[dict] = field(default_factory=list)
    none_fits: int = 0
    no_money: int = 0  # trades that the run itself held with nothing, because its cash was in use
    smaller: int = 0
    fees: float = 0.0
    traded: float = 0.0
    interest: float = 0.0
    currency: float = 0.0
    by_year: dict[int, float] = field(default_factory=dict)

    def run(self, trades: Sequence[Trade], shares: Sequence[float]) -> _Walk:
        self.cash = self.closed = float(self.terms.account)
        self.committed, self.held = 0.0, {}
        now = None
        for _, phase, k in _events(trades):
            trade = trades[k]
            then = trade.entry_ts if phase == _ENTRY else trade.exit_ts
            if self.charged and now is not None:
                self._borrowed(now, then)
            now = then
            if phase == _ENTRY:
                self._enter(k, trade, shares[k])
            elif k in self.held:
                self._leave(trade, *self.held.pop(k))
        return self

    def _borrowed(self, since: int, until: int) -> None:
        above = max(0.0, self.committed - self.closed)
        cost = above * (self.terms.financing_pct or 0.0) / 100 * (until - since) / 86400 / 365
        self.interest += cost
        self.cash -= cost
        self._close(-cost, until)

    def _close(self, profit: float, ts: int) -> None:
        self.closed += profit
        year = datetime.fromtimestamp(ts, UTC).year
        self.by_year[year] = self.by_year.get(year, 0.0) + profit

    def _order(self, shares: float, price: float) -> float:
        """Pay the fee, and the currency cost, of one order; the answer is what it cost."""
        fee = order_fee(
            shares,
            price,
            pct=self.pct,
            per_share=self.terms.fee_per_share,
            minimum=self.terms.min_fee,
        )
        exchange = shares * price * self._fx
        self.fees += fee
        self.currency += exchange
        self.traded += shares * price
        self.cash -= fee + exchange
        return fee + exchange

    @property
    def _fx(self) -> float:
        return (self.terms.fx_pct or 0.0) / 100 if self.charged else 0.0

    def _value(self, wanted: float, price: float) -> float:
        """The largest value that the account can hold and pay with its costs."""
        if self.terms.financing_pct is not None:
            return wanted
        per_share = self.terms.fee_per_share
        rate = self.pct / 100 if per_share is None else per_share / price
        free = self.cash - self.committed
        return min(
            wanted,
            (free - self.terms.min_fee) / (1 + self._fx),
            free / (1 + rate + self._fx),
        )

    def _enter(self, k: int, trade: Trade, share: float) -> None:
        if share <= ROUNDING:
            self.no_money += 1
            return
        price, wanted = trade.entry_price, share * self.closed
        value = self._value(wanted, price)
        count = max(0.0, value / price)
        count = math.floor(count + ROUNDING) if self.whole else count
        # What rounding leaves of cash that is all in use is no trade, also where parts are sold.
        if count * price <= abs(self.closed) * ROUNDING:
            self.none_fits += 1
            return
        # Paying the fee out of the cash is not borrowing, so a size is only called smaller when
        # the run itself borrowed for this trade.
        self.smaller += k in self.borrowed and value < wanted * (1 - ROUNDING)
        self.committed += count * price
        self.held[k] = (count, self._order(count, price))
        self.made.append({"bar": trade._entry_i, "shares": count, "price": price})

    def _leave(self, trade: Trade, count: float, paid: float) -> None:
        side = 1 if trade.direction == "long" else -1
        gain = side * (trade.exit_price - trade.entry_price) * count
        self.cash += gain
        self.committed -= count * trade.entry_price
        self._close(gain - paid - self._order(count, trade.exit_price), trade.exit_ts)


def tax_due(by_year: Mapping[int, float], pct: float) -> float:
    """The tax on each year's profit; a losing year lowers the profit of the years after it."""
    due = carried = 0.0
    for year in sorted(by_year):
        carried += by_year[year]
        due += max(0.0, carried) * pct / 100
        carried = min(0.0, carried)
    return due


def _against_volume(made: Sequence[dict], bars: pd.DataFrame) -> dict | None:
    """The bought shares over the average volume of the bars before the entry; None: no volume."""
    volume = bars["volume"].to_numpy("float64") if "volume" in bars else np.zeros(0)
    if not np.nansum(volume) > 0:
        return None
    parts = []
    for one in made:
        before = volume[max(0, one["bar"] - VOLUME_BARS) : one["bar"]]
        if len(before) == VOLUME_BARS and before.mean() > 0:
            parts.append(one["shares"] / float(before.mean()))
    if not parts:
        return {"entries": 0}
    return {"entries": len(parts), "middle": float(np.median(parts)), "largest": max(parts)}


def small_account(
    trades: Sequence[Trade],
    bars: pd.DataFrame,
    *,
    capital: float,
    pct: float,
    symbol: str,
    terms: Terms,
) -> dict:
    """The figures of the section; `trades` have no size yet and are not changed."""
    # Income would come into the sizes of the run's booking and not into the walk below.
    prices = bars.drop(columns=[name for name in INCOME if name in bars])
    booked = [copy.copy(trade) for trade in trades]
    exact = book(booked, prices, capital, pct / 100).final_equity / capital * terms.account
    shares, borrowed, overlap = shares_of_account(booked, capital)
    whole = "/" not in symbol
    walk = _Walk(terms, pct, whole, borrowed).run(booked, shares)
    per_year = measured_bars_per_year(bars["ts"].to_numpy("float64"))
    years = len(bars) / per_year if per_year else 0.0

    def yearly(final: float) -> float:
        return annual_return(terms.account, final, len(bars), per_year)

    rates = None
    if terms.rated:
        paid = _Walk(terms, pct, whole, borrowed, charged=True).run(booked, shares)
        tax = tax_due(paid.by_year, terms.tax_pct or 0.0)
        final = paid.closed - tax
        rates = {"interest": paid.interest, "currency": paid.currency, "tax": tax, "final": final}
        rates["year_pct"] = yearly(final)
    return {
        "whole": whole,
        "exact_final": exact,
        "exact_year_pct": yearly(exact),
        "final": walk.closed,
        "year_pct": yearly(walk.closed),
        "trades": len(booked),
        "made": walk.made,
        "none_fits": walk.none_fits,
        "no_money": walk.no_money,
        "smaller": walk.smaller,
        "orders": 2 * len(walk.made),
        "fees": walk.fees,
        "fees_year_pct": walk.fees / terms.account / years * 100 if years else 0.0,
        "fee_of_order_pct": walk.fees / walk.traded * 100 if walk.traded else 0.0,
        "volume": _against_volume(walk.made, bars),
        "overlap": overlap,
        "income_left_out": len(prices.columns) < len(bars.columns),
        "rates": rates,
    }


def _money(value: float) -> str:
    return f"{value:,.0f}" if value == round(value) else f"{value:,.2f}"


def _small(pct: float) -> str:
    """Two decimals; a small account is often far below that share of a day's volume."""
    return f"{pct:.2f}%" if pct >= 0.01 else "less than 0.01%"


def _fee_table(terms: Terms, pct: float) -> str:
    if terms.fee_per_share is None:
        said = f"the run's own {pct:g}% of the value of each order"
        return f"{said}, at least {terms.min_fee:,.2f} as you typed it" if terms.min_fee else said
    least = f", at least {terms.min_fee:,.2f} an order" if terms.min_fee else ""
    return f"{terms.fee_per_share:g} a share{least}, as you typed it"


def _trade_lines(found: dict) -> list[str]:
    total, whole = found["trades"], found["whole"]
    lacking = "Not one share fitted in" if whole else "The cash was used up in"
    lines = [f"{lacking} {found['none_fits']} of {total} trades."]
    if found["no_money"]:
        lines[0] += f" In {found['no_money']} the run itself had no free money."
    if found["smaller"]:
        size = "1 trade" if found["smaller"] == 1 else f"{found['smaller']} trades"
        lines.append(
            f"The run's sizes need borrowed money there. The cash made {size} smaller; type "
            "financing_pct to borrow here too."
        )
    if found["overlap"]:
        lines.append("Trades overlap. An open profit of another trade is not counted in a size.")
    return lines


def _volume_line(volume: dict | None) -> str:
    if volume is None:
        return "These bars hold no volume, so the order size is not compared with it."
    if not volume["entries"]:
        return f"No entry has {VOLUME_BARS} bars with volume before it to compare its size with."
    return (
        f"Order size against the average volume of the {VOLUME_BARS} bars before: middle "
        f"{_small(volume['middle'] * 100)}, largest {_small(volume['largest'] * 100)}."
    )


def _rate_lines(before: float, rates: dict, terms: Terms) -> list[str]:
    lines = []
    if terms.financing_pct is not None:
        lines.append(
            f"Borrowed money at {terms.financing_pct:g}% a year: {rates['interest']:,.2f}, on the "
            "entry value above the closed equity, by calendar day over 365."
        )
    if terms.fx_pct is not None:
        lines.append(
            f"Currency at {terms.fx_pct:g}% of each buy and each sale: {rates['currency']:,.2f}."
        )
    if terms.tax_pct is not None:
        lines.append(
            f"Tax at {terms.tax_pct:g}% of each UTC year's closed profit after all costs, losing "
            f"years carried on: {rates['tax']:,.2f}. Tax is taken off at the end, not year by "
            "year. This is arithmetic, not tax advice."
        )
    # A cost also leaves less money for the next trades, so the costs alone do not add up.
    smaller = before - rates["interest"] - rates["currency"] - rates["tax"] - rates["final"]
    lines.append(
        "Profit lost or saved because the account was smaller: "
        f"{round(smaller, 2) + 0.0:,.2f}."  # + 0.0: never "-0.00"
    )
    end = (
        f"Final amount after these rates: {rates['final']:,.2f} ({rates['year_pct']:.2f}% a year)."
    )
    return [*lines, end]


def section(found: dict, terms: Terms, pct: float, filled: str) -> list[str]:
    """The printed section; `filled` names the row of the late fills that it uses."""
    size = "whole shares" if found["whole"] else "parts of a unit"
    table = [
        ["", "final", "a year", "trades"],
        [f"exact sizes, {pct:g}% a side", f"{found['exact_final']:,.2f}"],
        [f"{size}, fees below", f"{found['final']:,.2f}"],
    ]
    table[1] += [f"{found['exact_year_pct']:.2f}%", str(found["trades"])]
    table[2] += [f"{found['year_pct']:.2f}%", str(len(found["made"]))]
    lines = [
        f"3. Your account of {_money(terms.account)}, filled {filled}:",
        text_table(table),
        f"Fee: {_fee_table(terms, pct)}. All fees: {found['fees']:,.2f}, "
        f"{found['fees_year_pct']:.2f}% of the account a year. The average fee of one order is "
        f"{found['fee_of_order_pct']:.2f}% of its value.",
        *_trade_lines(found),
        _volume_line(found["volume"]),
    ]
    if found["income_left_out"]:
        lines.append("Dividends and interest on cash are left out of this section.")
    return lines + (_rate_lines(found["final"], found["rates"], terms) if found["rates"] else [])
