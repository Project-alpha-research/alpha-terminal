"""The market list of each day: one small file per UTC day under `lists` in our state folder.

Why it is built this way: a list is chosen with today's volume, so it cannot be made again later.
The first list of a day is kept and never written over. It lies beside the `bars` folder and not in
it, because the daily backup leaves the bars out (LSE gives them again) and must take the lists.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from alpha_terminal.engine.datastore import _write_atomically
from alpha_terminal.home.universe import Market
from alpha_terminal.paths import state_dir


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
    _write_atomically(target.parent, target, payload)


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
