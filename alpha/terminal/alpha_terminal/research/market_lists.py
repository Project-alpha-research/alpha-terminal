"""The market list of each day: one small file per UTC day under `lists` in our state folder.

Why it is built this way: a list is chosen with today's volume, so it cannot be made again later.
The first list of a day is kept and never written over. It lies beside the `bars` folder and not in
it, because the daily backup leaves the bars out (LSE gives them again) and must take the lists.
Which held market is read although it is off the list is decided here too.
"""

from __future__ import annotations

import json
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

from alpha_terminal.files import write_whole
from alpha_terminal.home.universe import Market
from alpha_terminal.paths import state_dir

OFF_LIST_DAYS = 7
ENDED_ASK_DAYS = 30


class MarketListError(RuntimeError):
    """The day is not a day, or its list cannot be read."""


def _folder() -> Path:
    return state_dir() / "lists"


def _days() -> list[str]:
    """The days that have a list, oldest first."""
    return sorted(path.stem for path in _folder().glob("????-??-??.json"))


def write_list(day: date, markets: Sequence[Market]) -> None:
    target = _folder() / f"{day:%Y-%m-%d}.json"
    if target.exists():
        return
    rows = [{"symbol": m.symbol, "asset_class": m.asset_class} for m in markets]
    payload = json.dumps({"day": target.stem, "markets": rows}, indent=1).encode()
    write_whole(target, payload)


def off_list_due(rows: dict[str, dict], markets: Sequence[Market], today: date) -> list[Market]:
    """Stamp the rows of today's list with the day; give the other held markets due today."""
    on_list = {market.symbol for market in markets}
    due = []
    for symbol, row in rows.items():
        if symbol in on_list:
            row["listed"] = today.isoformat()
            continue
        if "listed" not in row:  # written before the field: read on a day means listed on that day
            refreshed = refreshed_on(row)
            row["listed"] = refreshed.isoformat() if refreshed else ""
        every = ENDED_ASK_DAYS if row.get("ended") else OFF_LIST_DAYS
        turn = today.toordinal() % every == zlib.crc32(symbol.encode()) % every
        if turn and "asset_class" in row:
            due.append(Market(symbol, row["asset_class"]))
    return due


def refreshed_on(row: Mapping | None) -> date | None:
    """The day the index row was written, or None when the row is missing or cannot be used."""
    if row is None or not isinstance(row.get("findings"), int):
        return None
    try:
        return date.fromisoformat(row.get("refreshed_at"))
    except (TypeError, ValueError):
        return None


def first_list_day() -> str | None:
    return next(iter(_days()), None)


def list_on(day: date | str) -> dict:
    """The market list of `day`, or the newest one before it: `text`, `day` and `markets`.

    `day` in the answer is the list's own day; it is None, with no markets, when no list is so old.
    """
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
    path = _folder() / f"{found}.json"
    try:
        markets = json.loads(path.read_bytes())["markets"]
        counts = Counter(row["asset_class"] for row in markets)
    # ValueError: not JSON or not UTF-8. The other two: JSON of another shape.
    except (ValueError, KeyError, TypeError) as error:
        raise MarketListError(
            f"The market list cannot be read: {path}. Restore it from the daily backup."
        ) from error
    groups = ", ".join(f"{count} {name}" for name, count in counts.items())
    which = f"The market list of {found}"
    if found != asked:
        which = f"No list was kept on {asked}; the newest one before it is of {found}"
    text = f"{which}: {len(markets)} markets ({groups})."
    return {"text": text, "day": found, "markets": markets}
