"""The result without one year, one trade or one market: what it hangs on.

A prompt that leads here: "Does run 12 hang on one lucky trade or one good year?" It is a part of
`luck_check(12)` from `alpha_terminal.luck`.

Why it is built this way: a good figure over all years can come from one of them, and the average
does not show it. So each part is left out in turn, and the change is printed. The years come from
the stored returns. A trade cannot be cut out of the returns, because the trades after it were sized
from the money it made: the trades are booked again without it, on the bars of the run and at its
cost. The markets come from the ledger, where a sweep over many markets leaves one run for each.
Nothing is chosen and nothing is written here, so no try is added.
"""

from __future__ import annotations

import contextlib
import copy
import io
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lse_terminal.backtest.contract import Trade

from alpha_terminal.engine.accounting import Account, account
from alpha_terminal.engine.checks import concentration
from alpha_terminal.engine.kinds import market_parts
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.recorded import Recorded, RecordedError, raw_trades
from alpha_terminal.engine.walkforward import returns_of
from alpha_terminal.luck.figures import a_year, growth
from alpha_terminal.reports.words import concentration_line
from alpha_terminal.text import day, table

MAX_TRADES = 200
BEST = (3, 5)
MIN_MARKETS = 3
FEW_NAMES = 5  # in the short text; one market list can hold 120 names
_CLOSING = (
    "Leaving out the best part always makes a result worse. The size of the change is the reading."
)


@dataclass(frozen=True)
class Without:
    """The figures and the text; the years can be cut to the ones that matter most."""

    data: dict
    trade_lines: list[str]
    market_lines: list[str]
    doubted: list[str]  # the markets whose row is labelled for look-ahead

    def lines(self, most: int | None = None) -> list[str]:
        """`most` prints only that many years, the ones that change the result most, and names
        only the first few markets with a doubt."""
        return [
            *_year_lines(self.data["years"], most),
            *self.trade_lines,
            *self.market_lines,
            *_doubt_lines(self.doubted, None if most is None else FEW_NAMES),
            _CLOSING,
        ]


def _doubt_lines(names: list[str], most: int | None) -> list[str]:
    if not names:
        return []
    more = f" and {len(names) - most} more" if most is not None and len(names) > most else ""
    return [f"Look-ahead suspected on: {', '.join(names[:most])}{more}."]


def _grown_a_year(returns: np.ndarray, per_year: float) -> float:
    if not len(returns) or not per_year > 0:
        return 0.0
    return a_year(float(growth(returns)[-1]), len(returns) / per_year)


def _furthest(each: Mapping[str, float], whole: float) -> str:
    """The part whose absence moves the result most; the first one when two move it equally."""
    return max(each, key=lambda name: abs(each[name] - whole))


def _pct(value: float) -> str:
    return f"{value:+.2f}%"


def _years(rec: Recorded) -> dict:
    """Each UTC calendar year with its own return, and the return a year of all other bars."""
    returns = np.array(rec.result["returns"], dtype="float64")
    years = pd.to_datetime(pd.Index(rec.result["ts"], dtype="int64"), unit="s").year.to_numpy()
    each = [
        {
            "year": int(year),
            "bars": int((years == year).sum()),
            "own": (float(growth(returns[years == year])[-1]) - 1) * 100,
            "without": _grown_a_year(returns[years != year], rec.per_year),
        }
        for year in np.unique(years)
    ]
    return {"all": _grown_a_year(returns, rec.per_year), "each": each}


def _year_lines(found: dict, most: int | None) -> list[str]:
    each, whole = found["each"], found["all"]
    if len(each) < 2:
        return ["This run holds one calendar year, so nothing is left without it."]
    ranked = sorted(each, key=lambda y: -abs(y["without"] - whole))
    top, shown, lines = ranked[0], each, []
    if most is not None and most < len(each):
        shown = sorted(ranked[:most], key=lambda y: y["year"])
        lines.append(
            f"The {most} years that change the result most; {len(each) - most} are not shown."
        )
    rows = [["Year", "Bars", "Its own return", "A year without it"]]
    rows += [
        [str(y["year"]), str(y["bars"]), f"{y['own']:+.1f}%", _pct(y["without"])] for y in shown
    ]
    return [
        *lines,
        table(rows),
        f"All years: {_pct(whole)} a year. The year whose absence changes it most: {top['year']} "
        f"({_pct(top['without'])}).",
    ]


class _Books:
    """The trades of the run, booked again without some of them, on the bars they count."""

    def __init__(self, rec: Recorded, raw: list[Trade], bars: pd.DataFrame) -> None:
        self.rec, self.raw, self.bars = rec, raw, bars

    def book(self, left_out: Sequence[int] = ()) -> tuple[list[Trade], Account]:
        gone = set(left_out)
        # The accounting writes sizes and profits on the trades it is given.
        trades = [copy.copy(t) for k, t in enumerate(self.raw) if k not in gone]
        return trades, account(trades, self.bars, self.rec.capital, self.rec.cost_pct / 100)

    def a_year(self, booked: Account) -> float:
        equity = np.array([value for _, value in booked.equity_curve], dtype="float64")
        return _grown_a_year(returns_of(equity), self.rec.per_year)


def _trade_name(trade: Trade) -> str:
    return (
        f"{trade.direction}, {day(int(trade.entry_ts))} to {day(int(trade.exit_ts))}, "
        f"{trade.pnl_pct:+.1f}%"
    )


def _trades(rec: Recorded, left: Callable[[], float]) -> tuple[dict, list[str]]:
    """Every trade left out in turn; with many trades, the ones with the largest profit or loss."""
    count = len(rec.result["trades"])
    if count < 2:
        none = "This run made no trades."
        one = "This run has one trade, so nothing is left without it."
        return {"count": count, "each": []}, [one if count else none]
    seconds = left()
    if seconds < 0:
        return {"count": count, "each": []}, [
            "The trades left out one by one did not fit in the time."
        ]
    # A script that prints would put its own text in front of this one. The limit is at least 1 s,
    # as for the starts.
    with contextlib.redirect_stdout(io.StringIO()):
        raw, bars = raw_trades(rec, seconds=max(seconds, 1.0))
    books = _Books(rec, raw, bars)
    trades, booked = books.book()
    whole = books.a_year(booked)
    pnls = [t.pnl for t in trades]
    largest = sorted(range(len(trades)), key=lambda k: -abs(pnls[k]))[:MAX_TRADES]
    each = []
    for k in sorted(largest):
        if left() < 0:
            break
        _, rest = books.book([k])
        each.append(
            {
                "trade": _trade_name(trades[k]),
                "without": books.a_year(rest),
                "final": rest.final_equity,
            }
        )
    ranked = sorted(range(len(trades)), key=lambda k: -pnls[k])
    gained = sum(pnl > 0 for pnl in pnls)
    # With fewer gains than n, the best n hold losing trades, and leaving those out helps.
    best = {
        n: books.a_year(books.book(ranked[:n])[1]) for n in BEST if n < len(trades) and n <= gained
    }
    found = {
        "count": len(trades),
        "gained": gained,
        "all": whole,
        "each": each,
        "without_best": best,
    }
    profit = concentration_line(concentration(pnls), rec.row.get("readings") or {})
    return found, [*_trade_lines(found, len(largest)), profit]


def _trade_lines(found: dict, asked: int) -> list[str]:
    count, whole, each = found["count"], found["all"], found["each"]
    line = f"All {count} trades: {_pct(whole)} a year."
    if each:
        top = max(each, key=lambda trade: abs(trade["without"] - whole))
        line += (
            f" The trade whose absence changes it most: {top['trade']}; without it "
            f"{_pct(top['without'])}."
        )
    lines = [line]
    if asked < count:
        lines.append(f"Left out one by one: the {asked} with the largest profit or loss.")
    if len(each) < asked:
        lines.append(f"{asked - len(each)} of {asked} trades did not fit in the time.")
    if best := found["without_best"]:
        told = "; ".join(f"without the best {n}: {_pct(pct)}" for n, pct in best.items())
        lines.append(f"W{told[1:]}.")
    gained = found["gained"]
    if few := [str(n) for n in BEST if gained < n < count]:
        head = "No trade" if not gained else f"Only {gained} trade{'' if gained == 1 else 's'}"
        lines.append(f"{head} gained, so the best {' or '.join(few)} are not left out.")
    return lines


def _same_test(rec: Recorded) -> dict[str, dict]:
    """The newest plain run of this script on each market, with equal settings, dates and cost."""

    def test_of(row: Mapping) -> tuple:
        options, costs = row.get("options") or {}, row.get("costs") or {}
        return (
            row.get("script_hash"),
            options.get("params") or {},
            options.get("from"),
            options.get("to"),
            market_parts(row)[1],
            costs.get("pct"),
        )

    wanted = test_of(rec.row)
    found = {}
    for row in read_rows():
        if row.get("kind") != "run" or "error" in (row.get("labels") or []):
            continue
        if test_of(row) == wanted:
            found[market_parts(row)[0]] = row
    return found


def _average(each: dict[str, float]) -> dict:
    """The mean of the markets, and the mean without the one that changes it most."""
    if len(each) < 2:
        return {"each": each}
    whole = float(np.mean(list(each.values())))
    rest = {
        name: float(np.mean([value for other, value in each.items() if other != name]))
        for name in each
    }
    name = _furthest(rest, whole)
    return {"each": each, "average": whole, "name": name, "without": rest[name]}


def _markets(rec: Recorded) -> tuple[dict, list[str], list[str]]:
    """The figures stored in the ledger for each market, their lines, and the doubted markets."""
    rows = _same_test(rec)
    figures = {
        name: _average(
            {
                market: float(value)
                for market, row in rows.items()
                if (value := (row.get("readings") or {}).get(key)) is not None
            }
        )
        for name, key in (("sharpe", "sharpeRatio"), ("return", "alphaReturnPerYearPct"))
    }
    doubted = [m for m, row in rows.items() if "lookahead-suspected" in (row.get("labels") or [])]
    lines = []
    if len(rows) < MIN_MARKETS:
        count = max(1, len(rows))
        lines.append(
            f"This rule was tested on {count} market{'' if count == 1 else 's'}. To test it on "
            "more, ask: test this rule on many markets."
        )
    else:
        if "name" in (sharpe := figures["sharpe"]):
            lines.append(
                f"Tested on {len(rows)} markets: average Sharpe {sharpe['average']:.2f}; without "
                f"{sharpe['name']} {sharpe['without']:.2f}."
            )
        if "name" in (pct := figures["return"]):
            lines.append(
                f"Average return a year ({len(pct['each'])} markets): {pct['average']:+.1f}%; "
                f"without {pct['name']} {pct['without']:+.1f}%."
            )
    return figures, lines, doubted


def without(rec: Recorded, left: Callable[[], float]) -> Without:
    """The result without each year, each trade and each market, within the seconds `left`."""
    try:
        trades, trade_lines = _trades(rec, left)
    except RecordedError as error:
        trades, trade_lines = {"count": 0, "each": []}, [f"Trades not left out: {error}"]
    try:
        markets, market_lines, doubted = _markets(rec)
    except LedgerError as error:
        markets, market_lines, doubted = {}, [str(error)], []
    data = {"years": _years(rec), "trades": trades, "markets": markets}
    return Without(data, trade_lines, market_lines, doubted)
