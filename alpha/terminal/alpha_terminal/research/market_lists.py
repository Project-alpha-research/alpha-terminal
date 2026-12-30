"""The market list of each day: one small file per UTC day under `lists` in our state folder.

Why it is built this way: a list is chosen with today's volume, so it cannot be made again later.
The first list of a day is kept and never written over. It lies beside the `bars` folder and not in
it, because the daily backup leaves the bars out (LSE gives them again) and must take the lists.
Which markets are read on a day is decided here too: a small stock, and a held market that is off
the list, has one day a week, and each market is read whole once in 30 days. So is the number of
refusals that end a market, because an ended one is asked so rarely.
"""

from __future__ import annotations

import contextlib
import json
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

from alpha_terminal.files import write_whole
from alpha_terminal.markets.universe import DAILY, SMALL, Market
from alpha_terminal.paths import state_dir

SMALL_DAYS = 7
OFF_LIST_DAYS = 7
ENDED_ASK_DAYS = 30
WHOLE_READ_DAYS = 30
# Shorter than a week, so that the second weekly reading is enough.
REFUSED_DAYS = 5


class MarketListError(RuntimeError):
    """The day is not a day, or its list cannot be read."""


def _folder() -> Path:
    return state_dir() / "lists"


def _days() -> list[str]:
    """The days that have a list, oldest first."""
    return sorted(path.stem for path in _folder().glob("????-??-??.json"))


def group_field(market: Market) -> dict[str, str]:
    """The field a stored row gets: a row without it is in the daily group, as every old one is."""
    return {} if market.group == DAILY else {"group": market.group}


def in_group(rows: Sequence[dict], group: str = DAILY) -> list[dict]:
    return [row for row in rows if row.get("group", DAILY) == group]


def write_list(day: date, markets: Sequence[Market]) -> None:
    target = _folder() / f"{day:%Y-%m-%d}.json"
    if target.exists():
        return
    rows = [{"symbol": m.symbol, "asset_class": m.asset_class, **group_field(m)} for m in markets]
    payload = json.dumps({"day": target.stem, "markets": rows}, indent=1).encode()
    write_whole(target, payload)


def _its_day(symbol: str, today: date, every: int) -> bool:
    """Has the market its day of reading today? It has one in `every` days, always the same."""
    return today.toordinal() % every == zlib.crc32(symbol.encode()) % every


def due_today(rows: dict[str, dict], markets: Sequence[Market], today: date) -> list[Market]:
    """The markets to read today: those of the list, then the held ones that are off it.

    The rows of today's list are stamped with the day and with their group.
    """
    on_list = {market.symbol: market for market in markets}
    due = [m for m in markets if m.group != SMALL or _its_day(m.symbol, today, SMALL_DAYS)]
    for symbol, row in rows.items():
        if symbol in on_list:
            row["listed"] = today.isoformat()
            row.pop("group", None)
            row.update(group_field(on_list[symbol]))
            continue
        if "listed" not in row:  # written before the field: read on a day means listed on that day
            refreshed = refreshed_on(row)
            row["listed"] = refreshed.isoformat() if refreshed else ""
        every = ENDED_ASK_DAYS if row.get("ended") else OFF_LIST_DAYS
        if _its_day(symbol, today, every) and "asset_class" in row:
            due.append(Market(symbol, row["asset_class"], row.get("group", DAILY)))
    return due


def refused_again(row: dict, today: date) -> bool:
    """Note a refusal of LSE (no bars, or a 404); has it refused for `REFUSED_DAYS` days by now?

    One refusal can pass by itself. A good answer writes a new row, and so empties the day.
    """
    row["refused"] = row.get("refused") or today.isoformat()
    return (today - date.fromisoformat(row["refused"])).days >= REFUSED_DAYS


def whole_due(symbol: str, refreshed: date, today: date) -> bool:
    """Has the market's day come since its last refresh? A day with no scan is not lost so."""
    # Not `hash`: Python changes it from one run to the next.
    offset = zlib.crc32(symbol.encode()) % WHOLE_READ_DAYS
    periods = [(day.toordinal() - offset) // WHOLE_READ_DAYS for day in (refreshed, today)]
    return periods[1] > periods[0]


def refreshed_on(row: Mapping | None) -> date | None:
    """The day the index row was written, or None when the row is missing or cannot be used."""
    if row is None or not isinstance(row.get("findings"), int):
        return None
    try:
        return date.fromisoformat(row.get("refreshed_at"))
    except (TypeError, ValueError):
        return None


def first_list_day(group: str = DAILY) -> str | None:
    """The first day with a list that holds markets of `group`; each list holds daily ones."""
    if group == DAILY:
        return next(iter(_days()), None)
    for day in _days():
        with contextlib.suppress(MarketListError):  # a damaged list tells nothing
            if in_group(_read_list(day)[0], group):
                return day
    return None


def _read_list(day: str) -> tuple[list[dict], Counter]:
    """The markets of a day that has a list, and how many there are of each kind."""
    path = _folder() / f"{day}.json"
    try:
        markets = json.loads(path.read_bytes())["markets"]
        return markets, Counter(
            row["asset_class"] + (" (small)" if row.get("group") == SMALL else "")
            for row in markets
        )
    # ValueError: not JSON or not UTF-8. The other two: JSON of another shape.
    except (ValueError, KeyError, TypeError) as error:
        raise MarketListError(
            f"The market list cannot be read: {path}. Restore it from the daily backup."
        ) from error


def _without_bars(markets: Sequence[dict]) -> str:
    """How many markets of the newest list have no bars in the library; "" when all have them."""
    # Imported here, because the library imports this module.
    from alpha_terminal.research.bars_store import rows_or_copy

    rows, damaged = rows_or_copy()
    if damaged and not rows:
        return (
            " How many of them have bars is not known, because the bars index cannot be read: "
            "run alpha-terminal scan to write it again."
        )
    held = {row["symbol"] for row in rows}
    count = sum(row["symbol"] not in held for row in markets)
    has = "has" if count == 1 else "have"
    return f" {count} of them {has} no bars in the library." if count else ""


def list_on(day: date | str | None = None) -> dict:
    """The market list of `day`, or the newest one before it: `text`, `day` and `markets`.

    Without a day it is the newest list, and the text also counts its markets without bars. `day` in
    the answer is the list's own day; it is None, with no markets, when no list is so old.
    """
    if day is None:
        days = _days()
        if not days:
            text = "No market list was kept yet. Run alpha-terminal scan to make the first one."
            return {"text": text, "day": None, "markets": []}
        newest = list_on(days[-1])
        return newest | {"text": newest["text"] + _without_bars(newest["markets"])}
    try:
        asked = f"{date.fromisoformat(day) if isinstance(day, str) else day:%Y-%m-%d}"
    except ValueError as error:
        raise MarketListError(f"Write the day as 2026-12-31, not {day!r}.") from error
    days = _days()
    found = max((d for d in days if d <= asked), default=None)
    if found is None:
        first = f"; the first one is of {days[0]}" if days else ""
        text = f"No market list was kept on or before {asked}{first}."
        return {"text": text, "day": None, "markets": []}
    markets, counts = _read_list(found)
    groups = ", ".join(f"{count} {name}" for name, count in counts.items())
    which = f"The market list of {found}"
    if found != asked:
        which = f"No list was kept on {asked}; the newest one before it is of {found}"
    text = f"{which}: {len(markets)} markets ({groups})."
    return {"text": text, "day": found, "markets": markets}
