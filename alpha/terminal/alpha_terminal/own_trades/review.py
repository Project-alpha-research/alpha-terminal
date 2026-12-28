"""The owner's own closed trades in plain numbers, from a file or from the demo account.

Example prompt: "Look at my paper trades. What do I earn per trade?"

    from alpha_terminal.own_trades.review import review_trades
    print(review_trades("paper"))
    print(review_trades("my-trades.csv", start=10000))

Why it is built this way: these are the owner's private trades. The file is read where it lies and
never copied, and nothing of it goes to the ledger, a log or an outside call. Nothing is tested on a
market, so there is no ledger row and no try. The text gives counts and sizes and lets them speak.
The file that was read, or the account, is always named, because a name can lie in three folders.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from lse_terminal.engine import config

from alpha_terminal.own_trades.habits import account_return, summary
from alpha_terminal.own_trades.read import (
    OwnTrade,
    OwnTrades,
    OwnTradesError,
    match_fills,
    read_file,
)
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, cut, day

PAPER = "paper"
MOST_FILLS = 500
DRAWS = 2000
SEED = 543
LOSSES_SHOWN, GAINS_SHOWN, OPEN_SHOWN = 5, 3, 5
NAME_CHARS, NAMES_CHARS = 40, 300  # a name from a file or an account can be of any length
OWN_CLOCK = (
    "Times without a zone are read on this Mac's clock. If they are New York times, add the zone, "
    "as in 2026-03-02T09:45-05:00."
)
PRIVATE = "Your file stays on this Mac. The assistant reads what is printed here."


@dataclass(frozen=True)
class SourcedTrades(OwnTrades):
    """`OwnTrades` with what the reader must know about where they come from."""

    notes: tuple[str, ...] = ()


def own_trades_from(
    source: str, symbol: str = "", *, api: TerminalApi | None = None
) -> SourcedTrades:
    """The trades of `"paper"`, `"paper:<account name>"` or a CSV file.

    `symbol` names the market of a replay export, or keeps one market of any other list. What cannot
    be read is an `OwnTradesError` with one sentence, or the terminal's own `TerminalApiError`.
    """
    source = str(source).strip()
    head, _, name = source.partition(":")
    if head.lower() == PAPER:
        found = _from_demo(name.strip(), api or TerminalApi())
    else:
        found = _from_file(source, symbol)
    wanted = symbol.strip().upper()
    if not wanted or found.kind == "replay":
        return found
    return replace(
        found,
        trades=[t for t in found.trades if t.symbol == wanted],
        still_open=[t for t in found.still_open if t.symbol == wanted],
        notes=(*found.notes, f"Only {cut(wanted, NAME_CHARS)} is counted."),
    )


def _from_demo(name: str, api: TerminalApi) -> SourcedTrades:
    accounts = api.get("/api/sim/accounts")
    if not accounts:
        raise OwnTradesError(
            "The terminal shows no demo account. Open one in the trading panel, then ask again."
        )
    names = [str(a.get("name") or a["id"]) for a in accounts]
    place = 0
    if name:
        same = [i for i, n in enumerate(names) if n.lower() == name.lower()]
        if not same:
            raise OwnTradesError(
                f"There is no demo account named {cut(name, NAME_CHARS)}. "
                f"Yours: {cut(', '.join(names), NAMES_CHARS)}."
            )
        place = same[0]
    fills = api.get("/api/sim/fills", {"account_id": accounts[place]["id"], "limit": MOST_FILLS})
    others = [n for i, n in enumerate(names) if i != place]
    notes = [f"Demo account {cut(names[place], NAME_CHARS)}."]
    if others:
        listed = cut(", ".join(others), NAMES_CHARS)
        notes[0] += f" Your other accounts: {listed} (ask with paper:<name>)."
    if len(fills) >= MOST_FILLS:
        notes.append(
            f"The terminal gives the newest {MOST_FILLS} fills only, so older trades are missing."
        )
    found = match_fills(
        {**f, "time": f.get("ts"), "closing": f.get("realized_pnl") is not None} for f in fills
    )
    if lots := _in_lots(fills, found):
        notes.append(lots)
    return SourcedTrades(**{**vars(found), "kind": PAPER}, notes=tuple(notes))


def _in_lots(fills: Sequence[dict], found: OwnTrades) -> str:
    """A sentence when the account's own money differs from quantity times price.

    One unit of a currency or a future can stand for a lot of thousands. The two sums can only be
    compared when every closing fill belongs to a trade in the list.
    """
    if found.still_open or found.headless or found.unread or not found.trades:
        return ""
    booked = sum(float(f["realized_pnl"]) for f in fills if f.get("realized_pnl") is not None)
    counted = sum(t.money for t in found.trades)
    if math.isclose(booked, counted, rel_tol=0.01, abs_tol=0.01 * len(fills)):
        return ""
    return (
        f"The demo account itself books {booked:+,.2f} for these trades: it counts some markets in "
        "lots, and the money below is quantity times price. The percent figures are not touched."
    )


def _shown(path: Path) -> str:
    home = Path.home()
    return f"~/{path.relative_to(home)}" if path.is_relative_to(home) else str(path)


def _find(source: str) -> Path:
    """The one file that `source` names; the text of an error never names another file."""
    if not source:
        raise OwnTradesError("Name a .csv file, or say paper for the demo account.")
    # Not `Path.expanduser`: it raises for the home folder of somebody who does not exist.
    asked = Path(os.path.expanduser(source))
    folders = [Path.cwd(), config.config_dir() / "workspace", Path.home() / "Downloads"]
    full = asked.is_absolute() or source.startswith("~")
    places = [asked] if full else [folder / asked for folder in folders]
    path = next((p for p in places if p.is_file()), None)
    if path is None and any(p.is_dir() for p in places):
        raise OwnTradesError(f"{asked.name} is a folder. Name the .csv file itself.")
    if path is None:
        where = (
            "that folder"
            if full
            else "the assistant's folder, the terminal's workspace or your Downloads folder"
        )
        raise OwnTradesError(f"There is no file {asked.name} in {where}.")
    if path.suffix.lower() != ".csv":
        raise OwnTradesError(f"{asked.name} is not a .csv file, and only those are read.")
    return path


def _from_file(source: str, symbol: str) -> SourcedTrades:
    try:
        path = _find(source)
        found = read_file(path, symbol.strip())
    except OSError as error:
        # The system says no to Downloads when the terminal has no permission for that folder.
        raise OwnTradesError(
            f"{Path(source).name} cannot be read: {error.strerror or 'the system refused it'}."
        ) from None
    notes = [f"Read: {_shown(path)}."]
    if found.kind == "replay" and any(not t.symbol for t in (*found.trades, *found.still_open)):
        notes.append("The file's name does not tell its market. Give symbol= to name it.")
    if found.own_clock:
        notes.append(OWN_CLOCK)
    return SourcedTrades(**vars(found), notes=tuple(notes))


def count(number: int, one: str, more: str) -> str:
    return f"{number:,} {one if number == 1 else more}"


def _range(values: np.ndarray) -> tuple[float, float] | None:
    """The 95% range of the mean: the trades drawn again; None for fewer than two."""
    if len(values) < 2:
        return None
    rng = np.random.default_rng(SEED)
    # One draw at a time: thousands of trades in one block would fill the memory.
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(DRAWS)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def rest_lines(found: OwnTrades) -> list[str]:
    """What is in the list and not in the results."""
    lines = []
    if n := len(found.still_open):
        names = ", ".join(_market(p.symbol) for p in found.still_open[:OPEN_SHOWN])
        more = ", ..." if n > OPEN_SHOWN else ""
        text = count(n, "position is", "positions are")
        lines.append(
            f"{text} still open ({names}{more}); what you already sold of "
            f"{'it' if n == 1 else 'them'} is not in these results."
        )
    if n := found.headless:
        text = count(n, "sale", "sales")
        lines.append(f"{text} of something bought before the list begins, left out.")
    if n := found.unread:
        lines.append(f"{count(n, 'row', 'rows')} could not be read and {_were(n)} left out.")
    return lines


def _were(number: int) -> str:
    return "was" if number == 1 else "were"


def _result_lines(numbers: dict, ranges: tuple) -> list[str]:
    even = numbers["trades"] - numbers["won"] - numbers["lost"]
    line = f"Won {numbers['won']:,}, lost {numbers['lost']:,}"
    line += f", exactly even {even:,}." if even else "."
    means = [
        f"mean {word} {numbers[key]:+.2f}%"
        for word, key in (("gain", "mean_win_pct"), ("loss", "mean_loss_pct"))
        if numbers[key] is not None
    ]
    if means:
        text = ", ".join(means)
        line += f" {text[0].upper()}{text[1:]}."
    each = numbers["money"] / numbers["trades"]
    lines = [
        line,
        f"Expectancy, the mean result of a trade: {numbers['expectancy_pct']:+.2f}% and "
        f"{each:+,.2f} in money.",
    ]
    if ranges[0] is None:
        lines.append("One trade gives no range.")
    else:
        (low, high), (less, most) = ranges
        lines.append(
            f"95% range {low:+.2f}% to {high:+.2f}%, and {less:+,.2f} to {most:+,.2f} in money. "
            "Trades held at the same time move together, so the true range is wider."
        )
    held = [
        f"{word} {numbers[key]:.1f} days"
        for word, key in (("winners", "days_won"), ("losers", "days_lost"))
        if numbers[key] is not None
    ]
    if held:
        lines.append(f"Holding time in the median: {', '.join(held)}.")
    return lines


def _market(symbol: str) -> str:
    return cut(symbol, NAME_CHARS) or "unnamed"


def _named(trades: Sequence[OwnTrade]) -> str:
    return "; ".join(
        f"{_market(t.symbol)} {day(t.closed.timestamp())} {t.pct:+.2f}%" for t in trades
    )


def _largest_lines(trades: Sequence[OwnTrade], total: float) -> list[str]:
    ranked = sorted(trades, key=lambda t: t.pct)
    losses = [t for t in ranked[:LOSSES_SHOWN] if t.pct < 0]
    gains = [t for t in ranked[::-1][:GAINS_SHOWN] if t.pct > 0]
    lines = [
        f"Largest {word}: {_named(few)}."
        for word, few in (("losses", losses), ("gains", gains))
        if few
    ]
    best = max(t.money for t in trades)
    if best <= 0:
        return [*lines, f"Total {total:+,.2f}. No trade gained money."]
    share = f" ({best / total:.0%} of it)" if total > 0 else ""
    lines.append(
        f"Total {total:+,.2f}. The best trade gave {best:+,.2f}{share}; "
        f"without it the total is {total - best:+,.2f}."
    )
    return lines


def _money_lines(found: SourcedTrades, start: float | None, grown: float | None) -> list[str]:
    fees = sum(t.fees for t in found.trades)
    if fees:
        lines = [f"Fees: {fees:,.2f} in all; they are in the results."]
    else:
        holder = "demo account gives" if found.kind == PAPER else "file holds"
        lines = [f"The {holder} no fees, so the results are before costs."]
    if found.kind == "replay":
        lines.append("The money is the replay's own; the percent figures come from the prices.")
    if start is None:
        return [*lines, "Give start=<money at the beginning> to see the account's return."]
    if grown is None:
        return [*lines, "The money was used up along the way, so there is no account return."]
    line = f"The account's return without deposits: {grown:+.2f}%, from a start of {start:,.2f}."
    return [*lines, f"{line} Open positions are not in it."]


def _start(start: float | None) -> float | None:
    if start is None:
        return None
    try:
        money = float(start)
    except (TypeError, ValueError):
        money = math.nan
    if not (math.isfinite(money) and money > 0):
        raise OwnTradesError("start= must be a number above 0: the money at the beginning.")
    return money


def review_trades(
    source: str, start: float | None = None, symbol: str = "", *, api: TerminalApi | None = None
) -> Reading:
    """What the owner's closed trades gave: wins, losses, the mean of a trade, and holding times.

    `source` is `"paper"` (the demo account), `"paper:<account name>"` or a CSV file: a full path,
    or a name in the assistant's folder, the terminal's workspace or Downloads. `start` is the money
    at the beginning. `symbol` names the market of a replay export, or keeps one market of a list.
    """
    try:
        money = _start(start)
        found = own_trades_from(source, symbol, api=api)
    except (OwnTradesError, TerminalApiError) as error:
        return Reading(str(error), {})
    trades = found.trades
    numbers = summary(trades)
    lines = [
        f"{count(len(trades), 'closed trade', 'closed trades')}. "
        "The fewer there are, the more one trade can change every number.",
        *found.notes,
    ]
    grown = None
    if trades:
        first, last = min(t.opened for t in trades), max(t.closed for t in trades)
        run = f"{day(first.timestamp())} to {day(last.timestamp())}"
        lines[0] = f"{lines[0]} They run from {run} (UTC days)."
        ranges = tuple(_range(np.array([getattr(t, k) for t in trades])) for k in ("pct", "money"))
        numbers |= {"range_pct": ranges[0], "range_money": ranges[1]}
        grown = None if money is None else account_return(trades, found.money_moves, money)
        lines += _result_lines(numbers, ranges)
        lines += _largest_lines(trades, numbers["money"])
        lines += _money_lines(found, money, grown)
        lines.append("Money is added up as the list gives it; no currency is converted.")
    lines += rest_lines(found)
    if found.kind != PAPER:
        lines.append(PRIVATE)
    return Reading("\n".join(lines), {**numbers, "account_return_pct": grown, "found": found})
