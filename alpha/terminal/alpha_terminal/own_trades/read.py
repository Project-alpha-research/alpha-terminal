"""Closed trades from a file or from fills, all in one form.

Why it is built this way: a position is one trade from the moment it is opened until it is flat
again, because that is how a person thinks of it; ten part sales are not ten wins. Prices are the
averages of what was bought and sold, and the fills that opened a position are kept beside them,
because a look at one day may only use what was paid before it. Nothing is guessed: a row that
cannot be read, or a sale of something that was bought before the list begins, is counted and told.
The file is only read. It is never copied, and no row of it goes to the ledger.

Two kinds of file are read. The terminal's own export of a replay: `Trade #,Type,Entry Price,Exit
Price,Lot Size,P&L,Entry Time,Exit Time` (times on the computer's clock, the market in the file's
name). And a plain list of fills: `time,symbol,side,qty,price` with an optional `fee`; `side` is
buy, sell, deposit or withdrawal, and for the last two `price` is the amount. A day without a clock
time is that UTC day, because the bars and every look at the trades count in UTC days.
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

EXPORT = ["Trade #", "Type", "Entry Price", "Exit Price", "Lot Size", "P&L", "Entry Time"]
FILLS = ["time", "symbol", "side", "qty", "price"]
MAX_BYTES = 5_000_000
_FLAT = 1e-9


class OwnTradesError(ValueError):
    """The trades cannot be read; the message is one plain sentence."""


@dataclass(frozen=True)
class Opening:
    """One fill that opened a position or added to it."""

    at: pd.Timestamp  # UTC
    qty: float
    price: float


@dataclass(frozen=True)
class OwnTrade:
    symbol: str
    side: int  # 1 long, -1 short
    qty: float
    entry: float
    exit: float
    opened: pd.Timestamp  # UTC
    closed: pd.Timestamp
    fees: float
    money: float  # after fees
    openings: tuple[Opening, ...]
    part_sold: bool = False  # a part was closed before the rest

    @property
    def pct(self) -> float:
        """The result in percent of the entry price, after fees."""
        gross = self.side * (self.exit / self.entry - 1)
        return 100.0 * (gross - self.fees / (self.qty * self.entry))


@dataclass(frozen=True)
class OpenTrade:
    """A position that is not flat yet; `entry` is the average price paid for it."""

    symbol: str
    side: int
    entry: float
    opened: pd.Timestamp
    openings: tuple[Opening, ...]
    part_sold: bool = False


@dataclass(frozen=True)
class OwnTrades:
    trades: list[OwnTrade]  # by the moment they were closed
    still_open: list[OpenTrade] = field(default_factory=list)
    unread: int = 0  # rows that could not be read
    headless: int = 0  # sales of something opened before the list begins
    money_moves: list[tuple[pd.Timestamp, float]] = field(default_factory=list)
    kind: str = "list"  # fills; "replay" for the terminal's export; "paper" for the demo account
    own_clock: bool = False  # a fill has a clock time without a zone


def _number(text: object) -> float:
    try:
        value = float(str(text).replace(",", "").strip())
    except ValueError:
        return math.nan
    return value if math.isfinite(value) else math.nan


def _on_own_clock(text: object) -> bool:
    """Whether this is a clock time without a zone; a day alone has no clock time."""
    if isinstance(text, int | float):
        return False
    said = str(text).strip()
    try:
        date.fromisoformat(said)
    except ValueError:
        return datetime.fromisoformat(said).tzinfo is None
    return False


def _utc(text: object) -> pd.Timestamp:
    """A clock time without a zone is on this computer's clock; a day alone is that UTC day."""
    if isinstance(text, int | float):
        return pd.Timestamp(text, unit="ms", tz="UTC")
    at = datetime.fromisoformat(str(text).strip())
    if at.tzinfo is None and not _on_own_clock(text):
        at = at.replace(tzinfo=UTC)
    return pd.Timestamp(at.astimezone()).tz_convert("UTC")


@dataclass
class _Open:
    side: int
    opened: pd.Timestamp
    bought: float = 0.0  # quantity that opened the position
    paid: float = 0.0
    left: float = 0.0
    got: float = 0.0
    fees: float = 0.0
    openings: list[Opening] = field(default_factory=list)
    part_sold: bool = False


def match_fills(fills: Iterable[dict]) -> OwnTrades:
    """Fills `{time, symbol, side, qty, price, fee, closing}` in any order, as trades.

    `closing` is True when the source says that a fill closed something (the demo account does).
    """
    rows, unread, moves, own_clock = [], 0, [], False
    for fill in fills:
        try:
            when = _utc(fill["time"])
            own_clock |= _on_own_clock(fill["time"])
        except (KeyError, ValueError, TypeError):
            unread += 1
            continue
        side = str(fill.get("side", "")).strip().lower()
        qty, price = _number(fill.get("qty")), _number(fill.get("price"))
        if side in ("deposit", "withdrawal") and price > 0:
            moves.append((when, price if side == "deposit" else -price))
        elif side in ("buy", "sell") and qty > 0 and price > 0:
            fee = _number(fill.get("fee") or 0)
            sign, symbol = 1 if side == "buy" else -1, str(fill.get("symbol", "")).strip().upper()
            closing = bool(fill.get("closing"))
            rows.append((when, symbol, sign, qty, price, 0 if math.isnan(fee) else fee, closing))
        else:
            unread += 1
    # Many lists begin with the newest fill. Two fills with the same time, as when a list gives only
    # days, must then be read from the bottom up: else the sale comes before its own purchase.
    if rows and rows[0][0] > rows[-1][0]:
        rows.reverse()
    held: dict[str, _Open] = {}
    trades: list[OwnTrade] = []
    headless = 0
    for when, symbol, sign, qty, price, fee, closing in sorted(rows, key=lambda r: r[0]):
        rest, position = qty, held.get(symbol)
        if position is None and closing:
            headless += 1
            continue
        if position is not None and sign != position.side:
            part = min(rest, position.left)
            position.left -= part
            position.got += part * price
            position.fees += fee * part / qty
            rest -= part
            if position.left <= _FLAT * position.bought:
                trades.append(_closed(symbol, position, when))
                del held[symbol]
                position = None
            else:
                position.part_sold = True
        if rest > _FLAT * qty:
            if position is None:
                position = held.setdefault(symbol, _Open(sign, when))
            position.bought += rest
            position.left += rest
            position.paid += rest * price
            position.fees += fee * rest / qty
            position.openings.append(Opening(when, rest, price))
    still = [
        OpenTrade(s, p.side, p.paid / p.bought, p.opened, tuple(p.openings), p.part_sold)
        for s, p in sorted(held.items())
    ]
    return OwnTrades(trades, still, unread, headless, sorted(moves), own_clock=own_clock)


def _closed(symbol: str, p: _Open, when: pd.Timestamp) -> OwnTrade:
    money = p.side * (p.got - p.paid) - p.fees
    return OwnTrade(
        symbol,
        p.side,
        p.bought,
        p.paid / p.bought,
        p.got / p.bought,
        p.opened,
        when,
        p.fees,
        money,
        tuple(p.openings),
        p.part_sold,
    )


def _export_row(row: dict, symbol: str) -> OwnTrade:
    side = {"BUY": 1, "SELL": -1}[row["Type"].strip().upper()]
    qty, entry, exit_ = (_number(row[c]) for c in ("Lot Size", "Entry Price", "Exit Price"))
    money = _number(row["P&L"])
    if not (qty > 0 and entry > 0 and exit_ > 0) or math.isnan(money):
        raise ValueError
    opened, closed = _utc(row["Entry Time"]), _utc(row["Exit Time"])
    # A lot is not one unit on every market, so the money is the file's own.
    openings = (Opening(opened, qty, entry),)
    return OwnTrade(symbol, side, qty, entry, exit_, opened, closed, 0.0, money, openings)


def _export_open(row: dict, symbol: str) -> OpenTrade:
    side, entry = {"BUY": 1, "SELL": -1}[row["Type"].strip().upper()], _number(row["Entry Price"])
    if not entry > 0:
        raise ValueError
    opened = _utc(row["Entry Time"])
    openings = (Opening(opened, _number(row.get("Lot Size")), entry),)
    return OpenTrade(symbol, side, entry, opened, openings)


def read_file(path: Path, symbol: str = "") -> OwnTrades:
    """The trades of one CSV file."""
    if not path.is_file():
        raise OwnTradesError(f"There is no file {path.name} there.")
    if path.stat().st_size > MAX_BYTES:
        raise OwnTradesError("The file is larger than 5 MB, so it is not a list of trades.")
    try:
        reader = csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines())
        rows, header = list(reader), reader.fieldnames or []
    except (UnicodeDecodeError, csv.Error):
        raise OwnTradesError(f"{path.name} is not a CSV text file.") from None
    names = [str(n).strip() for n in header]
    if all(column in names for column in EXPORT):
        named = re.fullmatch(r"backtest-(.+)-\d{4}-\d\d-\d\d.*", path.stem)
        market = (symbol or (named.group(1) if named else "")).upper()
        return _export(rows, market)
    if set(FILLS) <= {name.lower() for name in names}:
        return match_fills({str(k).strip().lower(): v for k, v in row.items()} for row in rows)
    raise OwnTradesError(
        "ALPHA reads the terminal's replay export, or a file with the columns "
        "time, symbol, side, qty, price and, when you have it, fee."
    )


def _export(rows: list[dict], market: str) -> OwnTrades:
    trades, unread, still = [], 0, []
    for row in rows:
        try:
            if (row.get("Exit Price") or "").strip() == "-":
                still.append(_export_open(row, market))
                continue
            trades.append(_export_row(row, market))
        except (KeyError, ValueError, AttributeError):
            unread += 1
    return OwnTrades(sorted(trades, key=lambda t: t.closed), still, unread, kind="replay")
