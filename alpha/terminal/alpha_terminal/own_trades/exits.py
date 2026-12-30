"""Two looks at the owner's own exits: gains against losses, and his holding times dealt out again.

Example prompt: "Do I sell my winners too early?"

    from alpha_terminal.own_trades.exits import exit_habits
    print(exit_habits("paper"))

Why it is built this way: the figures are those of `exit_moves.py`, each one a person can work out
by hand. The daily bars come from the bars library when it holds the market, else from LSE; a file
in My Data is read before both, for a market that `my_data` names. The request to LSE holds the name
of the market, as every chart does, and nothing else of the trades. It describes the past: there is
no ledger row and no try.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alpha_terminal.markets.bars import CALLS_PER_MINUTE, Pacer
from alpha_terminal.own_trades.exit_moves import (
    comparable,
    opened_on_one_day,
    other_exits,
    shares_taken,
)
from alpha_terminal.own_trades.read import OpenTrade, OwnTrade, OwnTradesError
from alpha_terminal.own_trades.review import NAME_CHARS, PAPER, PRIVATE, own_trades_from
from alpha_terminal.research.bars_store import BarsStoreError, stored_bars
from alpha_terminal.setup_lab.load import (
    MyData,
    SetupLabError,
    call_text,
    file_line,
    files_named,
    from_file,
    in_my_data,
    load_bars,
    no_file,
    not_asked,
)
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, cut

AFTER = (5, 20)
SEED = 568
# The dealt times need a table of every trade by every trade, so a very long list is cut.
MOST_TRADES = 2000
NAMES_SHOWN = 8
REASONS_SHOWN = 3  # of LSE; a file that was asked for always gets its own
SHARES_NOTE = (
    "The first share above the second means that gains are sold sooner than losses. In Odean's "
    "10,000 US accounts from 1987 to 1993 it was 15% of gains and 10% of losses; those accounts "
    "held several stocks at once."
)
ONE_AT_A_TIME = (
    "On no day you closed a position did you keep a second one. Both shares are then 100%, so "
    "there is nothing to compare."
)
NO_BARS_BESIDE = (
    "You did keep a second position on a day you sold, but no bars fit to show if it was a gain or "
    "a loss, so the shares of gains and losses taken cannot be compared."
)
LATER = "This uses later prices on purpose: it describes the past and is no rule."


def _names(symbol: str) -> list[str]:
    """How LSE may write the market: a file name turns the slash of a pair into another sign."""
    if not 0 < len(symbol) <= NAME_CHARS:  # no market; the name of a bars file has a limit
        return []
    names = [symbol, *(symbol.replace(sign, "/") for sign in "_-")]
    if len(symbol) == 6 and symbol.isalpha():
        names.append(f"{symbol[:3]}/{symbol[3:]}")
    return list(dict.fromkeys(names))


@dataclass
class _Bars:
    """The daily bars of each market, and what must be said of them."""

    found: dict[str, pd.DataFrame] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    silent: str = ""  # why the terminal did not answer
    files: dict[str, str] = field(default_factory=dict)  # the My Data file each market came from
    reasons: list[str] = field(default_factory=list)  # why a market has no bars


def _is_asked(symbol: str, my_data: MyData) -> bool:
    """Whether the caller asked for the file of this market, in any way to write its name."""
    return any(from_file(name, my_data) for name in _names(symbol))


def _file_of(symbol: str) -> str | None:
    """The first way to write this market that My Data has a price file for."""
    return next((name for name in _names(symbol) if in_my_data(name)), None)


def _bars(symbols: Iterable[str], api: TerminalApi | None, my_data: MyData) -> _Bars:
    # One load asks twice: for the bars and for the market's class.
    pacer, read = Pacer(CALLS_PER_MINUTE // 2), _Bars()
    for symbol in symbols:
        own_file = _is_asked(symbol, my_data)
        table = _from_my_data(symbol, api, read) if own_file else _from_library(symbol)
        for name in [] if own_file or table is not None or read.silent else _names(symbol):
            pacer.wait()
            try:
                table = load_bars(name, api=api, call="")
                break
            except SetupLabError:
                continue
            except TerminalApiError as error:
                if error.status is None:  # it does not answer, so the next market would wait too
                    read.silent = str(error)
                    break
                if len(read.reasons) < REASONS_SHOWN:
                    read.reasons.append(str(error))
        if table is None:
            read.missing.append(symbol)
        else:
            read.found[symbol] = table
    return read


def _from_my_data(symbol: str, api: TerminalApi | None, read: _Bars) -> pd.DataFrame | None:
    name = _file_of(symbol)
    if name is None:
        read.reasons.append(no_file(symbol))
        return None
    try:
        table = load_bars(name, my_data=True, api=api)
    except (SetupLabError, TerminalApiError) as error:
        read.reasons.append(str(error))
        return None
    read.files[symbol] = name
    return table


def _source_lines(read: _Bars, source: str, symbol: str, my_data: MyData) -> list[str]:
    """The files read, why a market has no bars, and the call that reads the files it left."""

    def again(names: list[str]) -> str:
        files = dict.fromkeys([*read.files.values(), *names])
        every = len(files) == len(read.found) + len(read.missing)
        return call_text(exit_habits, source, symbol=symbol, my_data=every or list(files))

    files = list(dict.fromkeys(read.files.values()))
    unread = [] if read.silent else [s for s in read.missing if not _is_asked(s, my_data)]
    unread = [name for s in unread if (name := _file_of(s))]
    said = [file_line(files), *dict.fromkeys(read.reasons), files_named(unread, again)]
    return [line for line in said if line]


def _from_library(symbol: str) -> pd.DataFrame | None:
    for name in _names(symbol):
        try:
            return stored_bars(name)
        except BarsStoreError:
            continue
    return None


def _times_held(trades: Sequence[OwnTrade], still_open: Sequence[OpenTrade]) -> int:
    """How many times a position was held through a day on which another one was closed."""
    spans = [(t.opened.floor("D"), t.closed.floor("D")) for t in trades]
    spans += [(t.opened.floor("D"), None) for t in still_open]
    days = {t.closed.floor("D") for t in trades}
    return sum(
        begun < day and (ended is None or day < ended) for day in days for begun, ended in spans
    )


def _after(trades: Sequence[OwnTrade], bars: dict[str, pd.DataFrame]) -> dict:
    """The mean move in the trade's direction after the close of the exit day, by its result."""
    moves: dict = {word: {n: [] for n in AFTER} for word in ("winners", "losers")}
    for t in trades:
        table = bars[t.symbol]
        days, close = table["ts"].to_numpy() // 86_400, table["close"].to_numpy()
        day = int(t.closed.timestamp()) // 86_400
        i = int(np.searchsorted(days, day))
        if t.pct == 0 or i >= len(days) or days[i] != day:
            continue
        for n in AFTER:
            if i + n < len(close):
                move = 100 * t.side * (close[i + n] / close[i] - 1)
                moves["winners" if t.pct > 0 else "losers"][n].append(move)
    return {
        word: {
            n: {"trades": len(v), "mean": float(np.mean(v)) if v else None} for n, v in by.items()
        }
        for word, by in moves.items()
    }


def _trades(number: int) -> str:
    return f"{number:,} trade" if number == 1 else f"{number:,} trades"


def _share_lines(found: dict, still_open: int, part_sold: bool) -> list[str]:
    def share(value: float | None, word: str) -> str:
        return f"had no {word} to take" if value is None else f"took {value:.0%} of your {word}"

    gains, losses = share(found["share_gains"], "gains"), share(found["share_losses"], "losses")
    if found["share_losses"] is not None and found["share_gains"] is not None:
        losses = losses.removeprefix("took ")
    lines = [
        f"On days you closed a position, you {gains} and {losses}.",
        f"Gains taken {found['gains_taken']}, held {found['gains_held']}. "
        f"Losses taken {found['losses_taken']}, held {found['losses_held']}. "
        "Each day you closed a position counts every position you held on it.",
        SHARES_NOTE,
    ]
    if part_sold:
        lines.insert(2, "A sale of a part counts on the day the position is closed.")
    if still_open:
        text = (
            "1 position that is still open is counted as held"
            if still_open == 1
            else (f"{still_open} positions that are still open are counted as held")
        )
        lines.append(f"{text}, from the day after the opening.")
    if n := found["no_bar"]:
        times = "1 time" if n == 1 else f"{n} times"
        lines.append(f"{times} a position had no bar on such a day, so it was not counted there.")
    return lines


def _dealt_lines(found: dict, trades: int, built: int) -> list[str]:
    """`built`: how many of the `trades` were opened on more than one day, so were not dealt."""
    told = []
    if built:
        was, does = ("was", "it does") if built == 1 else ("were", "they do")
        told = [f"{_trades(built)} {was} opened on more than one day, so {does} not count here."]
    if found["trades"] < 2:
        return [
            f"Fewer than 2 trades {'opened on one day ' if built else ''}have bars for every "
            "holding time, so your holding times cannot be dealt out again.",
            *told,
        ]
    counted = f"{found['trades']} of {_trades(trades)} count here"
    if late := trades - built - found["trades"]:
        counted += f": for {late if built else 'the others'} a dealt time ends after the newest bar"
    return [
        f"Your exits gave {_signed(found['own_pct'])} a trade. The same entries with your holding "
        f"times mixed gave {_signed(found['dealt_pct'])} (95% of the deals from "
        f"{_signed(found['low_pct'])} to {_signed(found['high_pct'])}).",
        f"Both leave at the close of a day and before costs, so the two are alike. {counted}.",
        *told,
    ]


def _signed(value: float) -> str:
    # Rounded first, so that -0.0 is not shown as a loss.
    return f"{round(value, 1) + 0.0:+.1f}%"


def _after_lines(found: dict) -> list[str]:
    lines = ["After your exits, the mean move in the direction of the trade:"]
    for word, by in found.items():
        parts = [
            f"no trade has {n} bars yet"
            if row["mean"] is None
            else f"{_signed(row['mean'])} in {n} bars ({_trades(row['trades'])})"
            for n, row in by.items()
        ]
        lines.append(f"{word.capitalize()}: {', '.join(parts)}.")
    return [*lines, LATER]


def _left_out_lines(
    missing: list[str], silent: str, outside: int, still_open: int, rows: int
) -> list[str]:
    lines = []
    if missing:
        names = ", ".join(
            cut(name, NAME_CHARS) or "a market without a name" for name in missing[:NAMES_SHOWN]
        )
        if len(missing) > NAMES_SHOWN:
            names += f" and {len(missing) - NAMES_SHOWN} more"
        whose = "its" if len(missing) == 1 else "their"
        lines.append(f"No bars for {names}, so {whose} trades are left out. {silent}".strip())
    if outside:
        does, has, it = ("does", "has", "it") if outside == 1 else ("do", "have", "them")
        lines.append(
            f"{_trades(outside)} {does} not fit the range of the day in the bars, as after a "
            f"split, or {has} no bar on a day you opened {it} or added to {it}: left out."
        )
    if still_open:
        text = "1 open position is" if still_open == 1 else f"{still_open:,} open positions are"
        lines.append(f"{text} left out for want of bars that fit.")
    if rows:
        text = "1 row of the list is" if rows == 1 else f"{rows:,} rows of the list are"
        lines.append(f"{text} left out: not readable, or bought before the list begins.")
    return lines


def exit_habits(
    source: str, symbol: str = "", *, my_data: MyData = False, api: TerminalApi | None = None
) -> Reading:
    """What the owner sells: gains or losses first, his holding times, and what came after.

    `source` and `symbol` are those of `review_trades`: `"paper"`, `"paper:<account name>"` or a CSV
    file. With many markets that are not in the bars library, give `run_python` a timeout of 600.
    `my_data=True` reads the bars of every market from the owner's files in My Data, and a list only
    those of the markets it names.
    """
    try:
        found = own_trades_from(source, symbol, api=api)
    except (OwnTradesError, TerminalApiError) as error:
        return Reading(str(error), {})
    lines = [f"{len(found.trades):,} closed {'trade' if len(found.trades) == 1 else 'trades'}."]
    lines += found.notes
    if not found.trades:
        lines.append("There is no closed trade, so there is no exit to look at.")
        return Reading("\n".join(lines), {"trades": 0})
    newest = found.trades[-MOST_TRADES:]
    if len(newest) < len(found.trades):
        lines.append(f"Only the newest {MOST_TRADES:,} are read here.")
    markets = dict.fromkeys(t.symbol for t in (*newest, *found.still_open))
    if stray := not_asked(my_data, [name for market in markets for name in _names(market)]):
        return Reading(stray, {})
    read = _bars(markets, api, my_data)
    bars, missing = read.found, read.missing
    trades, outside = comparable([t for t in newest if t.symbol in bars], bars)
    still_open, _ = comparable(found.still_open, bars)
    open_out = len(found.still_open) - len(still_open)
    lines += _source_lines(read, source, symbol, my_data)
    lines += _left_out_lines(missing, read.silent, outside, open_out, found.unread + found.headless)
    data = {"trades": len(trades), "outside_the_day": outside, "missing": missing}
    if not trades:
        lines.append("No trade can be set beside bars, so there is nothing to show.")
        return Reading("\n".join(lines), data)
    data["shares"] = shares_taken(trades, bars, still_open)
    one_day = [t for t in trades if opened_on_one_day(t)]
    data["dealt"] = other_exits(one_day, bars, SEED)
    data["after"] = _after(trades, bars)
    # Asked of every position read: one that was left out for want of bars was held all the same.
    if not _times_held(newest, found.still_open):
        lines.append(ONE_AT_A_TIME)
    elif _times_held(trades, still_open) == data["shares"]["no_bar"]:
        lines.append(NO_BARS_BESIDE)
    else:
        part_sold = any(t.part_sold for t in (*found.trades, *found.still_open))
        lines += _share_lines(data["shares"], len(still_open), part_sold)
    lines += _dealt_lines(data["dealt"], len(trades), len(trades) - len(one_day))
    lines += _after_lines(data["after"])
    lines.append(
        "Days are UTC days, and a day's bar also holds the hours before and after trading."
    )
    if found.kind != PAPER:
        lines.append(PRIVATE)
    return Reading("\n".join(lines), data)
